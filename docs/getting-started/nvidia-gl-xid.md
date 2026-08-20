# GL examples crash after ~60 s: `CUDA error 719`

**Symptom.** Any example with the GL viewer dies after roughly a minute with

```
Warp CUDA error 719: unspecified launch failure (in function wp_memcpy_d2h, ...)
```

followed by hundreds of the same error as the process tears down. The traceback points at whatever
touched the GPU next — usually a `.numpy()` readback of `body_q` — so it reads like a physics
divergence. It is not. Headless runs never fault.

**Fix — already applied.** `RenderingConfig.create_viewer` unsets `__GLX_VENDOR_LIBRARY_NAME`
before building the GL context, so GL renders on the integrated GPU and the dGPU is left doing
compute only. Nothing to remember at the call site; a note is printed when it kicks in:

```
  OpenGL was pinned to the NVIDIA GPU (__GLX_VENDOR_LIBRARY_NAME=nvidia); rendering on
  the integrated GPU instead. ...
```

This works because the variable is only a *manual override* for libglvnd, read lazily when a GLX
call first needs to pick a vendor — later than `create_viewer`. With it gone, libglvnd asks the
GLX server and picks the iGPU here (or NVIDIA on a machine that has nothing else), so removing it
is safe on any hardware. Verified: `GL_RENDERER` goes from `NVIDIA RTX A500 Laptop GPU/PCIe/SSE2`
to `Mesa Intel(R) Arc(tm) Graphics (MTL)` while warp still reports `cuda:0`.

For **non-ostrich** GL programs in the same session (rviz, blender) there is a `~/.bashrc` helper:

```bash
ostrich-gl() {
    env -u __GLX_VENDOR_LIBRARY_NAME "$@"
}
```

## What is actually happening

The kernel log has the real error, and it is not ours:

```
NVRM: Xid (PCI:0000:01:00): 13, Graphics Exception: SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed
NVRM: Xid 13, pid=..., name=python3, channel 0x..., Class 0000c7c0
```

**Xid 13** is a graphics-engine exception. `SKEDCHECK22_INVALIDATE_ACTIVE_QMD` is the GPU
*scheduler* failing to invalidate an **active QMD** — the descriptor for a compute grid launch.
Class `0000c7c0` is the Ampere compute class. It fires when **CUDA graph launches and OpenGL
contend for the same GPU**.

That explains the misleading symptoms:

* `compute-sanitizer` finds nothing — there is no illegal access.
* warp's `verify_cuda` never flags a kernel — it checks after every `wp.launch`, but the fault
  lands inside `wp.capture_launch`, which is not checked.
* The error surfaces on the *next* readback, far from the cause.

Always trust the Xid over the CUDA error:

```bash
journalctl -k | grep SKEDCHECK22
```

## Why unsetting one variable fixes it

`__GLX_VENDOR_LIBRARY_NAME` is a **libglvnd** variable. When a program calls `glXCreateContext`,
libglvnd must choose whose GLX implementation to load — `libGLX_nvidia.so` or `libGLX_mesa.so`.
Setting it to `nvidia` forces every GL window onto the discrete GPU, where it then competes with
CUDA. Unsetting it renders on the integrated GPU and leaves the dGPU doing compute only.

Nothing is lost:

* **CUDA is unaffected.** It never goes through libglvnd; warp still reports `cuda:0` as the
  NVIDIA device and runs at full speed.
* **No interop is needed.** ViewerGL's `ENABLE_CUDA_INTEROP` is `False` in the pinned newton, so
  GL uploads go through a host readback anyway — it never needed to share the CUDA device.

On the affected laptop the variable comes from `~/.config/hypr/hyprland.conf` (standard
NVIDIA-on-Hyprland boilerplate), so every application in the session inherits it.

## Measurements

Driving the Odin sim with the viewer on an RTX A500 Laptop GPU (driver 610.57.04):

| configuration | survives |
|---|---|
| OpenGL on the dGPU, Fast DDS | 169 segments (~7 s) |
| OpenGL on the dGPU, Zenoh | 1579 (~63 s) |
| OpenGL on the iGPU, Fast DDS | 1505 (~60 s) |
| stock `examples/helhest/lidar_teleop.py`, dGPU | ~64 s |
| **OpenGL on the iGPU + Zenoh** | **6003 segments / 4 min 12 s, zero errors, zero Xid** |

GPU *load* strongly modulates time-to-fault: with other CUDA and GL processes running for hours,
even a headless run degraded and faulted in ~5 s, against zero errors on an idle GPU. Compare
timings only at comparable machine state.

## Not the cause

Each of these was removed and re-tested; the fault survived all of them. Recorded so nobody
repeats the search: the rendered point cloud, `log_contacts`, varying array lengths, CUDA-GL
interop, VRAM exhaustion, the CUDA mempool release threshold, per-tick device allocation,
`rclpy`/DDS entirely, terrain mesh size, the ray-cast (disabled, chunked, and replaced with a
native heightfield collider), GPU idle starvation, `log_state`, and the shape of the stepping loop.

## If it comes back

The driver was upgraded on 2026-08-19 (`nvidia-open-dkms` 610.43.02 → 610.57.04). The previous
package is still in `/var/cache/pacman/pkg/`, so a downgrade is a clean, reversible test:

```bash
sudo pacman -U /var/cache/pacman/pkg/nvidia-open-dkms-610.43.02-2-x86_64.pkg.tar.zst \
               /var/cache/pacman/pkg/nvidia-utils-610.43.02-2-x86_64.pkg.tar.zst
# then reboot
```
