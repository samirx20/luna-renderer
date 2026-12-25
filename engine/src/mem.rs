use ash::vk;
use crate::vk_ctx::VkContext;
use std::collections::VecDeque;
use std::sync::Mutex;

// ---------------------------------------------------------------------------------------------------------------------
// Exported Win32 handles (`OPAQUE_WIN32`). An exported NT handle holds a reference on its memory object: while it is
// open the driver (dxgkrnl) keeps the whole allocation pinned, even after `vkFreeMemory`. Every handle exported here is
// closed when its buffer / image goes. Importers (OIDN's CUDA / HIP, Qt's Vulkan device in the 3D view) never own it:
// their imports keep their own reference, so closing ours never pulls memory from under them.
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CloseHandle(handle: isize) -> i32;
}

/// Closes an exported Win32 handle and zeroes it (a second call is a no-op). 0 and -1 (INVALID_HANDLE_VALUE) are
/// never closed.
pub fn close_win32_handle(handle: &mut isize) {
    let h = std::mem::replace(handle, 0);
    if h == 0 || h == -1 {
        return;
    }
    #[cfg(windows)]
    unsafe {
        CloseHandle(h);
    }
}

/// Exported presentation images retired by `GpuImage::destroy` whose handles stay open a little longer: the 3D view
/// may still be importing the last frame that named them (it reads the handles from the frame it was handed, on
/// its own thread). Only the newest `RETIRED_KEEP` stay open (one colour + depth generation, bounded VRAM: the
/// handles of older ones are closed as newer ones arrive). Keeping them open also means a fresh export can't be given
/// the same handle value as an image the view may still name.
const RETIRED_KEEP: usize = 2;
static RETIRED_HANDLES: Mutex<VecDeque<isize>> = Mutex::new(VecDeque::new());

fn retire_win32_handle(handle: &mut isize) {
    let h = std::mem::replace(handle, 0);
    if h == 0 || h == -1 {
        return;
    }
    let mut closing: Vec<isize> = Vec::new();
    {
        let mut q = RETIRED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(h);
        while q.len() > RETIRED_KEEP {
            if let Some(old) = q.pop_front() {
                closing.push(old);
            }
        }
    }
    for mut old in closing {
        close_win32_handle(&mut old);
    }
}

/// The staging memory `GpuBuffer::write_runs` holds at most.
pub const RUNS_CHUNK: u64 = 64 * 1024 * 1024;

/// A piece of run `run`: `len` bytes from its byte `from`, at `src` in the staging buffer, for `dst` in the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunCopy {
    pub run: usize,
    pub from: u64,
    pub src: u64,
    pub dst: u64,
    pub len: u64,
}

/// Runs (offset in the buffer, length) as the copies of staging buffers of at most `chunk` bytes, a long run cut.
pub fn run_chunks(runs: impl Iterator<Item = (u64, u64)>, chunk: u64) -> Vec<Vec<RunCopy>> {
    let mut out: Vec<Vec<RunCopy>> = Vec::new();
    let mut used = chunk;
    for (run, (at, len)) in runs.enumerate() {
        let mut from = 0;
        while from < len {
            if used == chunk {
                out.push(Vec::new());
                used = 0;
            }
            let n = (len - from).min(chunk - used);
            if let Some(c) = out.last_mut() {
                c.push(RunCopy { run, from, src: used, dst: at + from, len: n });
            }
            used += n;
            from += n;
        }
    }
    out
}

/// Where `data` differs from what a buffer holds, as (first element, count); all of it when `held` is empty.
pub fn changed_runs<T: bytemuck::Pod>(held: &[T], data: &[T]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, d) in data.iter().enumerate() {
        if held.get(i).is_some_and(|h| bytemuck::bytes_of(h) == bytemuck::bytes_of(d)) {
            continue;
        }
        match runs.last_mut() {
            Some((at, n)) if *at + *n == i => *n += 1,
            _ => runs.push((i, 1)),
        }
    }
    runs
}

/// The most a table's change is copied behind the frame that is drawn (its staging memory lives until the copy is done).
const QUEUED_MOST: usize = 8 << 20;

/// Brings a storage buffer to `data`: only what differs from `held` (what it holds now) is written, a table that has
/// outgrown it gets a new one with some room (scene_geometry.rs room_for; the exact size on a full card). Whether the
/// buffer is another one. A little (a slider's step, a lamp dragged) is written behind the frame that is drawn, and nobody
/// waits; else what may read the buffer is waited for here.
pub fn put_table<T: bytemuck::Pod>(
    ctx: &VkContext,
    buf: &mut Option<GpuBuffer>,
    held: &mut Vec<T>,
    data: &[T],
) -> Result<bool, String> {
    let unit = std::mem::size_of::<T>() as u64;
    let need = data.len() as u64 * unit;
    let new = !buf.as_ref().is_some_and(|b| b.size >= need);
    if new {
        if let Some(old) = buf.take() {
            ctx.wait_in_flight()?;
            old.destroy(ctx);
        }
        held.clear();
        let left = ctx.vram_free_headroom().saturating_sub(ctx.render_floor());
        let roomy = crate::scene_geometry::room_for(need, left, ctx.max_storage_buffer_range) / unit * unit;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let make = |size: u64| GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
        *buf = Some(make(roomy).or_else(|_| make(need))?);
    }
    let runs: Vec<(u64, std::borrow::Cow<[u8]>)> = changed_runs(held, data)
        .into_iter()
        .map(|(at, n)| (at as u64 * unit, std::borrow::Cow::Borrowed(bytemuck::cast_slice(&data[at..at + n]))))
        .collect();
    // unknown until the write is done
    held.clear();
    if let Some(b) = buf.as_ref().filter(|_| !runs.is_empty()) {
        b.write_behind(ctx, &runs)?;
    }
    held.extend_from_slice(data);
    Ok(new)
}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub device_address: vk::DeviceAddress,
    pub mapped: *mut u8,
    pub win32_handle: isize,
    /// POSIX `OPAQUE_FD` exported once at creation (`new_exportable` on Linux / BSD), -1 = none. After OIDN imports
    /// it the GPU driver owns the fd (CUDA / HIP semantics), so it is never closed here.
    pub ext_fd: i32,
}

/// Whether an error of this engine's (its text, as every call here gives it) is the card or the machine out of memory.
pub fn out_of_memory(e: &str) -> bool {
    [vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, vk::Result::ERROR_OUT_OF_HOST_MEMORY].iter().any(|r| e.contains(&r.to_string()))
}

/// `ci` for one queue family, or for the `families` that both use the buffer (`VkContext::families_of`).
fn shared_by<'a>(ci: vk::BufferCreateInfo<'a>, families: &'a Option<[u32; 2]>) -> vk::BufferCreateInfo<'a> {
    match families {
        Some(f) => ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
        None => ci.sharing_mode(vk::SharingMode::EXCLUSIVE),
    }
}

/// The most bytes an upload has waiting in system memory at a time (`GpuBuffer::new_device_with`).
const STAGING_RUN: vk::DeviceSize = 32 << 20;

impl GpuBuffer {
    pub fn new(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
        need_bda: bool,
    ) -> Result<Self, String> {
        let alloc_size = size.max(16);
        let mut usage = usage;
        if need_bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        unsafe {
            let families = ctx.families_of(usage);
            let ci = shared_by(vk::BufferCreateInfo::default().size(alloc_size).usage(usage), &families);
            let buffer = ctx
                .device
                .create_buffer(&ci, None)
                .map_err(|e| format!("create_buffer: {e}"))?;
            let req = ctx.device.get_buffer_memory_requirements(buffer);
            let mem_type = match ctx.find_memory_type(req.memory_type_bits, mem_flags) {
                Ok(t) => t,
                Err(e) => {
                    ctx.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };

            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            if need_bda {
                alloc_ci = alloc_ci.push_next(&mut alloc_flags);
            }
            let memory = match ctx.allocate(&alloc_ci) {
                Ok(m) => m,
                Err(e) => {
                    ctx.device.destroy_buffer(buffer, None);
                    return Err(format!("allocate_memory ({} bytes): {e}", req.size));
                }
            };
            let undo = |why: String| {
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
                why
            };
            ctx.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| undo(format!("bind_buffer_memory: {e}")))?;

            let device_address = if need_bda {
                ctx.device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            } else {
                0
            };

            let mapped = if mem_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                ctx.device
                    .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())
                    .map_err(|e| undo(format!("map_memory: {e}")))? as *mut u8
            } else {
                std::ptr::null_mut()
            };

            Ok(Self {
                buffer,
                memory,
                size: alloc_size,
                device_address,
                mapped,
                win32_handle: 0,
                ext_fd: -1,
            })
        }
    }

    /// A device-local buffer whose memory is exported for zero-copy sharing with OIDN (or any CUDA / HIP / SYCL
    /// consumer): `OPAQUE_WIN32` on Windows, `OPAQUE_FD` on Linux / BSD (`VK_KHR_external_memory_fd`).
    pub fn new_exportable(ctx: &VkContext, size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        if ctx.supports_win32_interop {
            Self::new_exportable_win32(ctx, size, usage)
        } else if ctx.supports_fd_interop {
            Self::new_exportable_fd(ctx, size, usage)
        } else {
            Err("no external memory interop (VK_KHR_external_memory_win32 / _fd) on this device".into())
        }
    }

    /// The exported handle as OIDN imports it: Win32 when one was exported, else the fd; None for plain buffers.
    pub fn external_handle(&self) -> Option<crate::oidn::ExternalMemHandle> {
        if self.win32_handle != 0 {
            Some(crate::oidn::ExternalMemHandle::Win32(self.win32_handle))
        } else if self.ext_fd >= 0 {
            Some(crate::oidn::ExternalMemHandle::Fd(self.ext_fd))
        } else {
            None
        }
    }

    pub fn new_exportable_win32(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, String> {
        if !ctx.supports_win32_interop {
            return Err("Win32 external memory interop not supported".into());
        }
        let (buffer, memory, size) =
            Self::create_exported(ctx, size, usage, vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32)?;
        let ext = ctx.ext_mem_win32.as_ref().ok_or("ext_mem_win32 missing")?;
        let info = vk::MemoryGetWin32HandleInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
        let win32_handle = match unsafe { ext.get_memory_win32_handle(&info) } {
            Ok(h) => h as isize,
            Err(e) => {
                unsafe {
                    ctx.device.destroy_buffer(buffer, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(format!("get_memory_win32_handle(buffer): {e}"));
            }
        };
        Ok(Self {
            buffer,
            memory,
            size,
            device_address: 0,
            mapped: std::ptr::null_mut(),
            win32_handle,
            ext_fd: -1,
        })
    }

    /// POSIX twin of [`Self::new_exportable_win32`]: memory exported once as an `OPAQUE_FD` (`vkGetMemoryFdKHR`).
    pub fn new_exportable_fd(ctx: &VkContext, size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        let ext = ctx
            .ext_mem_fd
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_memory_fd not enabled".to_string())?;
        let (buffer, memory, size) =
            Self::create_exported(ctx, size, usage, vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)?;
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let fd = match unsafe { ext.get_memory_fd(&info) } {
            Ok(fd) => fd,
            Err(e) => {
                unsafe {
                    ctx.device.destroy_buffer(buffer, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(format!("get_memory_fd(buffer): {e}"));
            }
        };
        Ok(Self {
            buffer,
            memory,
            size,
            device_address: 0,
            mapped: std::ptr::null_mut(),
            win32_handle: 0,
            ext_fd: fd,
        })
    }

    /// Buffer + dedicated device-local memory exportable as `handle_type`; returns (buffer, memory, memory size).
    fn create_exported(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, vk::DeviceSize), String> {
        let alloc_size = size.max(256);
        unsafe {
            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
            let ci = vk::BufferCreateInfo::default()
                .size(alloc_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext_buf_ci);
            let buffer = ctx
                .device
                .create_buffer(&ci, None)
                .map_err(|e| format!("create_buffer(exportable): {e}"))?;
            let req = ctx.device.get_buffer_memory_requirements(buffer);
            let mem_type = ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

            let mut export_alloc = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
            let mut dedicated_ci = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type)
                .push_next(&mut export_alloc)
                .push_next(&mut dedicated_ci);
            let memory = match ctx.allocate(&alloc_ci) {
                Ok(m) => m,
                Err(e) => {
                    ctx.device.destroy_buffer(buffer, None);
                    return Err(format!("allocate_memory(exportable {} bytes): {e}", req.size));
                }
            };
            if let Err(e) = ctx.device.bind_buffer_memory(buffer, memory, 0) {
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
                return Err(format!("bind_buffer_memory(exportable): {e}"));
            }
            Ok((buffer, memory, req.size))
        }
    }

    pub fn new_device_from_bytes(
        ctx: &VkContext,
        data: &[u8],
        usage: vk::BufferUsageFlags,
        need_bda: bool,
    ) -> Result<Self, String> {
        let mut left = data;
        Self::new_device_with(ctx, data.len() as vk::DeviceSize, 1, usage, need_bda, |run| {
            let (now, rest) = left.split_at(run.len());
            run.copy_from_slice(now);
            left = rest;
        })
    }

    /// A device-local buffer of `size` bytes that `fill` writes, run after run in order (each a whole number of `unit`
    /// bytes, at most `STAGING_RUN`): what is on its way to the card never takes more than one run of system memory.
    pub fn new_device_with(
        ctx: &VkContext,
        size: vk::DeviceSize,
        unit: usize,
        usage: vk::BufferUsageFlags,
        need_bda: bool,
        mut fill: impl FnMut(&mut [u8]),
    ) -> Result<Self, String> {
        let dst = Self::new(
            ctx,
            size.max(16),
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            need_bda,
        )?;
        if size == 0 {
            return Ok(dst);
        }
        let run = (STAGING_RUN - STAGING_RUN % unit.max(1) as vk::DeviceSize).min(size);
        let staging = match Self::new(
            ctx,
            run,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        ) {
            Ok(b) => b,
            Err(e) => {
                dst.destroy(ctx);
                return Err(e);
            }
        };
        let mut at = 0;
        let mut copied = Ok(());
        while at < size && copied.is_ok() {
            let n = run.min(size - at);
            // SAFETY: `run` mapped bytes, and no copy from them is under way (submit_one_shot waits)
            fill(unsafe { std::slice::from_raw_parts_mut(staging.mapped, n as usize) });
            copied = ctx.submit_one_shot(|cmd| unsafe {
                let region = [vk::BufferCopy::default().dst_offset(at).size(n)];
                ctx.device.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &region);
            });
            at += n;
        }
        staging.destroy(ctx);
        match copied {
            Ok(()) => Ok(dst),
            Err(e) => {
                dst.destroy(ctx);
                Err(e)
            }
        }
    }

    /// LUNA-NEXT rank 4 (out-of-core geometry): a buffer in system RAM the GPU reads in place (host-visible, coherent,
    /// never a device-local type: `VkContext::find_memory_type_without`), written straight (`write_runs`); with
    /// TRANSFER_DST so it can be patched like a device buffer (a sculpt step's runs), and a device address when
    /// `need_bda` (BLAS build inputs). Err when the device has no such memory type or the RAM isn't there.
    pub fn new_host(
        ctx: &VkContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        need_bda: bool,
    ) -> Result<Self, String> {
        let alloc_size = size.max(16);
        let mut usage = usage | vk::BufferUsageFlags::TRANSFER_DST;
        if need_bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        unsafe {
            let families = ctx.families_of(usage);
            let ci = shared_by(vk::BufferCreateInfo::default().size(alloc_size).usage(usage), &families);
            let buffer = ctx.device.create_buffer(&ci, None).map_err(|e| format!("create_buffer: {e}"))?;
            let req = ctx.device.get_buffer_memory_requirements(buffer);
            let mem_type = match ctx.find_memory_type_without(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ) {
                Ok(t) => t,
                Err(e) => {
                    ctx.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc_ci = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
            if need_bda {
                alloc_ci = alloc_ci.push_next(&mut alloc_flags);
            }
            let memory = match ctx.allocate(&alloc_ci) {
                Ok(m) => m,
                Err(e) => {
                    ctx.device.destroy_buffer(buffer, None);
                    return Err(format!("allocate_memory ({} bytes, system RAM): {e}", req.size));
                }
            };
            let undo = |why: String| {
                ctx.device.destroy_buffer(buffer, None);
                ctx.device.free_memory(memory, None);
                why
            };
            ctx.device.bind_buffer_memory(buffer, memory, 0).map_err(|e| undo(format!("bind_buffer_memory: {e}")))?;
            let device_address = if need_bda {
                ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            } else {
                0
            };
            let mapped = ctx
                .device
                .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())
                .map_err(|e| undo(format!("map_memory: {e}")))? as *mut u8;
            Ok(Self { buffer, memory, size: alloc_size, device_address, mapped, win32_handle: 0, ext_fd: -1 })
        }
    }

    /// Overwrites the start of a device-local buffer made with TRANSFER_DST (new_device_from_bytes) through a
    /// staging copy, waiting for it: the buffer, its address and every descriptor naming it stay as they are.
    pub fn write_device(&self, ctx: &VkContext, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() as vk::DeviceSize > self.size {
            return Err(format!("write_device: {} bytes into a buffer of {}", data.len(), self.size));
        }
        let staging = Self::new(
            ctx,
            data.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        staging.write_mapped(data);
        let copied = ctx.submit_one_shot(|cmd| unsafe {
            let region = [vk::BufferCopy::default().size(data.len() as vk::DeviceSize)];
            ctx.device.cmd_copy_buffer(cmd, staging.buffer, self.buffer, &region);
        });
        staging.destroy(ctx);
        copied
    }

    /// Writes `runs` (byte offset, bytes) into the buffer, the rest left as it is: straight into system RAM when it is
    /// mapped, else through staging copies of at most `RUNS_CHUNK` bytes each, waited for. The runs must not
    /// overlap. The caller has waited for whatever may read them, and made the buffer with TRANSFER_DST.
    pub fn write_runs(&self, ctx: &VkContext, runs: &[(u64, std::borrow::Cow<[u8]>)]) -> Result<(), String> {
        if let Some((at, b)) = runs.iter().find(|(at, b)| at + b.len() as u64 > self.size) {
            return Err(format!("write_runs: {} bytes at {at} into a buffer of {}", b.len(), self.size));
        }
        if !self.mapped.is_null() {
            for (at, b) in runs {
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.mapped.add(*at as usize), b.len()) };
            }
            return Ok(());
        }
        let total: u64 = runs.iter().map(|(_, b)| b.len() as u64).sum();
        if total == 0 {
            return Ok(());
        }
        let staging = Self::new(
            ctx,
            total.min(RUNS_CHUNK),
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let mut done = Ok(());
        for chunk in run_chunks(runs.iter().map(|(at, b)| (*at, b.len() as u64)), RUNS_CHUNK) {
            let regions: Vec<vk::BufferCopy> = chunk
                .iter()
                .map(|c| {
                    let from = &runs[c.run].1[c.from as usize..(c.from + c.len) as usize];
                    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), staging.mapped.add(c.src as usize), from.len()) };
                    vk::BufferCopy { src_offset: c.src, dst_offset: c.dst, size: c.len }
                })
                .collect();
            done = ctx.submit_one_shot(|cmd| unsafe {
                ctx.device.cmd_copy_buffer(cmd, staging.buffer, self.buffer, &regions);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            });
            if done.is_err() {
                break;
            }
        }
        staging.destroy(ctx);
        done
    }

    /// `n` elements from byte `from`, brought back to the processor: straight out of system RAM when it is mapped, else
    /// through staging copies, waited for. The buffer was made with TRANSFER_SRC. What the card is to write must be
    /// submitted already.
    pub fn read<T: bytemuck::Pod>(&self, ctx: &VkContext, from: u64, n: usize) -> Result<Vec<T>, String> {
        let mut out = vec![T::zeroed(); n];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        let size = bytes.len() as u64;
        if from + size > self.size {
            return Err(format!("read: {size} bytes at {from} of a buffer of {}", self.size));
        }
        if size == 0 {
            return Ok(out);
        }
        let mapped = !self.mapped.is_null();
        let (seen, copied) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::PipelineStageFlags2::TRANSFER);
        let barrier = |cmd, src: (vk::PipelineStageFlags2, vk::AccessFlags2), dst: (vk::PipelineStageFlags2, vk::AccessFlags2)| {
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(dst.0)
                .dst_access_mask(dst.1)];
            unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
        };
        let to_host = (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ);
        if mapped {
            ctx.submit_one_shot(|cmd| barrier(cmd, (seen, vk::AccessFlags2::MEMORY_WRITE), to_host))?;
            unsafe { std::ptr::copy_nonoverlapping(self.mapped.add(from as usize), bytes.as_mut_ptr(), bytes.len()) };
            return Ok(out);
        }
        // (memory the processor caches, where there is some: it reads the other kind a word at a time)
        let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let run = size.min(STAGING_RUN);
        let make = |f| Self::new(ctx, run, vk::BufferUsageFlags::TRANSFER_DST, f, false);
        let staging = make(plain | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|_| make(plain))?;
        let mut done = Ok(());
        for (i, part) in bytes.chunks_mut(run as usize).enumerate() {
            let at = from + i as u64 * run;
            done = ctx.submit_one_shot(|cmd| {
                barrier(cmd, (seen, vk::AccessFlags2::MEMORY_WRITE), (copied, vk::AccessFlags2::TRANSFER_READ));
                let region = [vk::BufferCopy::default().src_offset(at).size(part.len() as u64)];
                unsafe { ctx.device.cmd_copy_buffer(cmd, self.buffer, staging.buffer, &region) };
                barrier(cmd, (copied, vk::AccessFlags2::TRANSFER_WRITE), to_host);
            });
            if done.is_err() {
                break;
            }
            unsafe { std::ptr::copy_nonoverlapping(staging.mapped, part.as_mut_ptr(), part.len()) };
        }
        staging.destroy(ctx);
        done.map(|()| out)
    }

    /// Copies `regions` of `from` (made with TRANSFER_SRC) into this buffer (made with TRANSFER_DST), card to card,
    /// waited for.
    pub fn take_from(&self, ctx: &VkContext, from: &GpuBuffer, regions: &[vk::BufferCopy]) -> Result<(), String> {
        if regions.is_empty() {
            return Ok(());
        }
        if regions.iter().any(|r| r.src_offset + r.size > from.size || r.dst_offset + r.size > self.size) {
            return Err(format!("take_from: a run past a buffer of {} or {}", from.size, self.size));
        }
        ctx.submit_one_shot(|cmd| unsafe {
            let all = vk::PipelineStageFlags2::ALL_COMMANDS;
            let copy = vk::PipelineStageFlags2::TRANSFER;
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(copy)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            ctx.device.cmd_copy_buffer(cmd, from.buffer, self.buffer, regions);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(copy)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        })
    }

    /// Zeros into `runs` (byte offset, bytes, both whole words), by the card itself. As `write_runs` else.
    pub fn write_zeros(&self, ctx: &VkContext, runs: &[(u64, u64)]) -> Result<(), String> {
        if runs.iter().any(|&(at, n)| at + n > self.size || at % 4 != 0 || n % 4 != 0) {
            return Err(format!("write_zeros: a run past a buffer of {}, or of part of a word", self.size));
        }
        let runs: Vec<(u64, u64)> = runs.iter().copied().filter(|r| r.1 > 0).collect();
        if !self.mapped.is_null() {
            for &(at, n) in &runs {
                unsafe { std::ptr::write_bytes(self.mapped.add(at as usize), 0, n as usize) };
            }
            return Ok(());
        }
        if runs.is_empty() {
            return Ok(());
        }
        ctx.submit_one_shot(|cmd| unsafe {
            for &(at, n) in &runs {
                ctx.device.cmd_fill_buffer(cmd, self.buffer, at, n, 0);
            }
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
        })
    }

    /// As `write_runs` in one copy, without waiting for it: the queue runs it after every frame already submitted and
    /// before every later one (the barriers), and the context frees the staging memory once it is done. The buffer is
    /// freed only after `wait_in_flight`, which the copy is under.
    pub fn write_runs_queued(&self, ctx: &VkContext, runs: &[(u64, &[u8])]) -> Result<(), String> {
        if runs.is_empty() || runs.iter().any(|(at, b)| b.is_empty() || at + b.len() as u64 > self.size) {
            return Err(format!("write_runs_queued: {} runs that don't fit a buffer of {}", runs.len(), self.size));
        }
        let bytes: vk::DeviceSize = runs.iter().map(|r| r.1.len() as u64).sum();
        let staging = Self::new(
            ctx,
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let mut region: Vec<vk::BufferCopy> = Vec::with_capacity(runs.len());
        let mut done = 0u64;
        for (at, b) in runs {
            // SAFETY: the staging buffer is mapped and as large as all runs together
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), staging.mapped.add(done as usize), b.len()) };
            region.push(vk::BufferCopy { src_offset: done, dst_offset: *at, size: b.len() as u64 });
            done += b.len() as u64;
        }
        let from = staging.buffer;
        ctx.submit_ahead(Some(staging), |cmd| unsafe {
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let copy = vk::PipelineStageFlags::TRANSFER;
            let none = vk::DependencyFlags::empty();
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            ctx.device.cmd_pipeline_barrier(cmd, all, copy, none, &before, &[], &[]);
            ctx.device.cmd_copy_buffer(cmd, from, self.buffer, &region);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            ctx.device.cmd_pipeline_barrier(cmd, copy, all, none, &after, &[], &[]);
        })
    }

    /// `write_runs` behind the frame that is drawn, so nobody waits; more than `QUEUED_MOST`, or no memory for that: once
    /// everything that may read them is done.
    pub fn write_behind(&self, ctx: &VkContext, runs: &[(u64, std::borrow::Cow<[u8]>)]) -> Result<(), String> {
        let some: Vec<(u64, &[u8])> = runs.iter().filter(|(_, b)| !b.is_empty()).map(|(at, b)| (*at, &b[..])).collect();
        let bytes: usize = some.iter().map(|r| r.1.len()).sum();
        if bytes == 0 || (bytes <= QUEUED_MOST && self.write_runs_queued(ctx, &some).is_ok()) {
            return Ok(());
        }
        ctx.wait_in_flight()?;
        self.write_runs(ctx, runs)
    }

    pub fn write_mapped(&self, data: &[u8]) {
        assert!(!self.mapped.is_null() && data.len() as u64 <= self.size);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len());
        }
    }

    /// `write_mapped`, `at` bytes into the buffer.
    pub fn write_mapped_at(&self, at: usize, data: &[u8]) {
        assert!(!self.mapped.is_null() && (at + data.len()) as u64 <= self.size);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(at), data.len());
        }
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        unsafe {
            if !self.mapped.is_null() {
                ctx.device.unmap_memory(self.memory);
            }
            ctx.device.destroy_buffer(self.buffer, None);
        }
        ctx.give_back(self.memory, self.size);
        // OIDN imported it with its own reference (it never takes ownership of a Win32 handle): ours goes now, or the
        // allocation stays pinned for the life of the process
        close_win32_handle(&mut self.win32_handle);
    }
}

/// One stretch of the card's memory for buffers that are never in use together, each lot laid from its start: the live
/// view's reservoirs and the path tracer's pool (renderer.rs `trace_room`). A buffer in it has no memory of its own
/// (`GpuBuffer::memory` null), and holds whatever the other lot left there.
pub struct SharedRoom {
    memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    kind: u32,
}

impl SharedRoom {
    const STEP: vk::DeviceSize = 4096;
    const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
        vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
            | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
            | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
    );

    /// The room buffers of `sizes` take side by side.
    pub fn bytes_for(sizes: &[vk::DeviceSize]) -> vk::DeviceSize {
        sizes.iter().map(|s| (*s).max(16).next_multiple_of(Self::STEP)).sum()
    }

    fn buffer(ctx: &VkContext, size: vk::DeviceSize) -> Result<(vk::Buffer, vk::MemoryRequirements), String> {
        unsafe {
            let families = ctx.families_of(Self::USAGE);
            let ci = shared_by(vk::BufferCreateInfo::default().size(size.max(16)).usage(Self::USAGE), &families);
            let buffer = ctx.device.create_buffer(&ci, None).map_err(|e| format!("create_buffer: {e}"))?;
            Ok((buffer, ctx.device.get_buffer_memory_requirements(buffer)))
        }
    }

    pub fn new(ctx: &VkContext, size: vk::DeviceSize) -> Result<Self, String> {
        let (buffer, req) = Self::buffer(ctx, size)?;
        unsafe { ctx.device.destroy_buffer(buffer, None) };
        let kind = ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let ci = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind);
        let memory = ctx.allocate(&ci).map_err(|e| format!("allocate_memory ({} bytes): {e}", req.size))?;
        Ok(Self { memory, size: req.size, kind })
    }

    /// A buffer of `size` bytes laid at `at`, which moves on past it. None: it doesn't fit here.
    pub fn place(&self, ctx: &VkContext, at: &mut vk::DeviceSize, size: vk::DeviceSize) -> Result<Option<GpuBuffer>, String> {
        let (buffer, req) = Self::buffer(ctx, size)?;
        let from = at.next_multiple_of(req.alignment.max(1));
        let fits = from + req.size <= self.size && req.memory_type_bits & (1 << self.kind) != 0;
        let bound = if fits { unsafe { ctx.device.bind_buffer_memory(buffer, self.memory, from) } } else { Ok(()) };
        if !fits || bound.is_err() {
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return bound.map(|()| None).map_err(|e| format!("bind_buffer_memory: {e}"));
        }
        *at = from + req.size;
        Ok(Some(GpuBuffer {
            buffer,
            memory: vk::DeviceMemory::null(),
            size: size.max(16),
            device_address: 0,
            mapped: std::ptr::null_mut(),
            win32_handle: 0,
            ext_fd: -1,
        }))
    }

    /// Nothing laid in it is in use any more.
    pub fn destroy(self, ctx: &VkContext) {
        ctx.give_back(self.memory, self.size);
    }
}

pub struct GpuImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub alloc_size: vk::DeviceSize,
    pub win32_handle: isize,
    pub dedicated: bool,
    /// Mip levels in the image (and its view): 1 for render targets, `full_mip_count` for sampled textures.
    pub mip_levels: u32,
}

/// The full mip chain of a w x h image: floor(log2(max(w, h))) + 1 levels (down to 1 x 1).
pub fn full_mip_count(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// How a view of a sampled image reads: a grey of 16 bits in all three colours, opaque, as an RGBA picture of it would;
/// any other as it is.
pub fn read_as(format: vk::Format) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    match format {
        vk::Format::R16_UNORM => vk::ComponentMapping { r: S::R, g: S::R, b: S::R, a: S::ONE },
        _ => vk::ComponentMapping::default(),
    }
}

/// Side of mip `level` of a `size`-texel side (never below 1).
pub fn mip_extent(size: u32, level: u32) -> u32 {
    (size >> level).max(1)
}

impl GpuImage {
    pub fn new_2d(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        export_win32: bool,
    ) -> Result<Self, String> {
        Self::new_2d_mips(ctx, width, height, format, usage, 1, export_win32)
    }

    /// A 2D image with `mip_levels` levels (clamped to 1..=full_mip_count) whose view covers every level.
    pub fn new_2d_mips(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        mip_levels: u32,
        export_win32: bool,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let mip_levels = mip_levels.clamp(1, full_mip_count(w, h));
        let do_export = export_win32 && ctx.supports_win32_interop;
        unsafe {
            let mut ext_img_ci = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let mut ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(mip_levels)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if do_export {
                ci = ci.push_next(&mut ext_img_ci);
            }
            let image = ctx
                .device
                .create_image(&ci, None)
                .map_err(|e| format!("create_image: {e}"))?;
            let req = ctx.device.get_image_memory_requirements(image);
            let mem_type = ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

            let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let mut dedicated_ci = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let mut alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            if do_export {
                alloc_ci = alloc_ci.push_next(&mut export_alloc).push_next(&mut dedicated_ci);
            }
            let memory = match ctx.allocate(&alloc_ci) {
                Ok(m) => m,
                Err(e) => {
                    ctx.device.destroy_image(image, None);
                    return Err(format!("allocate_memory(image {}x{}): {e}", w, h));
                }
            };
            if let Err(e) = ctx.device.bind_image_memory(image, memory, 0) {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
                return Err(format!("bind_image_memory: {e}"));
            }

            let mut win32_handle: isize = 0;
            if do_export {
                let got = match ctx.ext_mem_win32.as_ref() {
                    Some(ext) => {
                        let info = vk::MemoryGetWin32HandleInfoKHR::default()
                            .memory(memory)
                            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
                        ext.get_memory_win32_handle(&info)
                            .map(|h| h as isize)
                            .map_err(|e| format!("get_memory_win32_handle: {e}"))
                    }
                    None => Err("ext_mem_win32 missing".to_string()),
                };
                match got {
                    Ok(h) => win32_handle = h,
                    Err(e) => {
                        ctx.device.destroy_image(image, None);
                        ctx.device.free_memory(memory, None);
                        return Err(e);
                    }
                }
            }

            let view_ci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .components(read_as(format))
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let view = match ctx.device.create_image_view(&view_ci, None) {
                Ok(v) => v,
                Err(e) => {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                    close_win32_handle(&mut win32_handle);
                    return Err(format!("create_image_view: {e}"));
                }
            };
            if win32_handle != 0 {
                // handed to VK_QUEUE_FAMILY_EXTERNAL at the end of every command buffer of this context, taken back
                // at the start of the next (VkContext::note_exported_image)
                ctx.note_exported_image(image, true);
            }

            Ok(Self {
                image,
                memory,
                view,
                format,
                width: w,
                height: h,
                alloc_size: req.size,
                win32_handle,
                dedicated: do_export,
                mip_levels,
            })
        }
    }

    /// Layout change of mips `base_mip .. base_mip + level_count` (colour, layer 0), full memory barrier.
    pub fn transition_mips(
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        base_mip: u32,
        level_count: u32,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: base_mip,
                level_count,
                base_array_layer: 0,
                layer_count: 1,
            });
        let barriers = [barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    pub fn transition(
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let barriers = [barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        ctx.drop_view(self.view);
        unsafe {
            ctx.device.destroy_image(self.image, None);
        }
        ctx.give_back(self.memory, self.alloc_size);
        if self.win32_handle != 0 {
            ctx.note_exported_image(self.image, false);
            // the exported handle pins the allocation (~40 MB of colour + depth at 1080p) until it is closed: kept
            // open only while the view may still import the frame that named it (bounded, see RETIRED_KEEP)
            retire_win32_handle(&mut self.win32_handle);
        }
    }
}
