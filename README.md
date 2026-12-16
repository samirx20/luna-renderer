# Luna

Luna is a hardware ray-traced renderer written in Rust, Vulkan 1.3 (ray query) and Slang, with a thin C++ Hydra render delegate. It was built as the renderer of Rostrum 3D.

- **Live view:** ReSTIR DI/GI with SVGF denoising, and optional DLSS 4.5 Ray Reconstruction.
- **Final renders:** a wavefront path tracer with a Principled (OpenPBR) BSDF matched to Cycles, hair, volumes (NanoVDB), decals and caustics. Denoising uses Intel Open Image Denoise 2 with zero-copy Vulkan sharing.
- **Memory:** it renders 4K stills on a 4 GB GPU, using sparse textures and a VRAM budget.

## Layout

| Folder | What it is |
|---|---|
| `engine/` | The Rust crate `rostrum-rt`. It builds `rostrum_rt.dll` (cdylib + rlib) and the `rt_bench` tool. |
| `engine/shaders/` | Slang shaders, compiled to SPIR-V by `build.rs`. |
| `hydra/` | `hdRostrumRT`, the C++ Hydra render delegate (display name "Luna"). |
| `resources/`, `plugInfo.root.json` | USD plugin registration. |

## Building (Windows)

You need:
- Rust (stable)
- the [Slang](https://github.com/shader-slang/slang) compiler: `slangc` on `PATH`, or the `SLANGC` environment variable
- a GPU and driver with Vulkan 1.3 and ray query
- for the Hydra delegate: Visual Studio 2022 Build Tools, CMake, Ninja, and an OpenUSD SDK folder containing `usd/`, `tbb/` and `python/313/`

Build just the engine:

```
cd engine
cargo build --release
```

Build the engine and the Hydra delegate into `.build\install`:

```
set ROSTRUM3D_SDK=C:\path\to\sdk
build.bat
```

Optional extras:
- **Open Image Denoise 2:** loaded at run time when `OpenImageDenoise.dll` is found. `ROSTRUM_RT_OIDN_DEVICE=cpu|cuda|hip|sycl|metal` forces a backend.
- **DLSS Ray Reconstruction:** compiled in only when the NVIDIA DLSS SDK is present (see `engine/build.rs`). The SDK is not included here.

`build.rs` and `build.bat` also look in Rostrum's tool folders (`%USERPROFILE%\.rostrum\...`) by default. The environment variables above override them.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
