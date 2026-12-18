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
            let ci = vk::BufferCreateInfo::default()
                .size(alloc_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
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
            let memory = match ctx.device.allocate_memory(&alloc_ci, None) {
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
            let memory = match ctx.device.allocate_memory(&alloc_ci, None) {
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
        let size = (data.len() as vk::DeviceSize).max(16);
        let staging = Self::new(
            ctx,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        if !data.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len());
            }
        }
        let dst = match Self::new(
            ctx,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            need_bda,
        ) {
            Ok(b) => b,
            Err(e) => {
                staging.destroy(ctx);
                return Err(e);
            }
        };
        let copied = ctx.submit_one_shot(|cmd| unsafe {
            let region = [vk::BufferCopy::default().size(size)];
            ctx.device.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &region);
        });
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
    /// never a device-local type: `VkContext::find_memory_type_without`), `data` written straight into it; with
    /// TRANSFER_DST so it can be patched like a device buffer (flush_vert_patches' copies), and a device address when
    /// `need_bda` (BLAS build inputs). Err when the device has no such memory type or the RAM isn't there.
    pub fn new_host_from_bytes(
        ctx: &VkContext,
        data: &[u8],
        usage: vk::BufferUsageFlags,
        need_bda: bool,
    ) -> Result<Self, String> {
        let alloc_size = (data.len() as vk::DeviceSize).max(16);
        let mut usage = usage | vk::BufferUsageFlags::TRANSFER_DST;
        if need_bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        unsafe {
            let ci = vk::BufferCreateInfo::default().size(alloc_size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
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
            let memory = match ctx.device.allocate_memory(&alloc_ci, None) {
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
            if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, data.len());
            }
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

    pub fn write_mapped(&self, data: &[u8]) {
        assert!(!self.mapped.is_null() && data.len() as u64 <= self.size);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len());
        }
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        unsafe {
            if !self.mapped.is_null() {
                ctx.device.unmap_memory(self.memory);
            }
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
        // OIDN imported it with its own reference (it never takes ownership of a Win32 handle): ours goes now, or the
        // allocation stays pinned for the life of the process
        close_win32_handle(&mut self.win32_handle);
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
            let memory = match ctx.device.allocate_memory(&alloc_ci, None) {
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
        unsafe {
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
            ctx.device.free_memory(self.memory, None);
        }
        if self.win32_handle != 0 {
            ctx.note_exported_image(self.image, false);
            // the exported handle pins the allocation (~40 MB of colour + depth at 1080p) until it is closed: kept
            // open only while the view may still import the frame that named it (bounded, see RETIRED_KEEP)
            retire_win32_handle(&mut self.win32_handle);
        }
    }
}

#[cfg(test)]
mod handle_tests {
    use super::*;

    #[test]
    fn out_of_memory_is_told_from_other_errors() {
        assert!(out_of_memory(&format!("allocate_memory (9 bytes): {}", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)));
        assert!(out_of_memory(&format!("create_image: {}", vk::Result::ERROR_OUT_OF_HOST_MEMORY)));
        assert!(!out_of_memory(&format!("create_image: {}", vk::Result::ERROR_DEVICE_LOST)));
    }

    #[test]
    fn close_zeroes_and_skips_invalid() {
        let mut none = 0isize;
        close_win32_handle(&mut none);
        assert_eq!(none, 0);
        let mut invalid = -1isize;
        close_win32_handle(&mut invalid);
        assert_eq!(invalid, 0);
    }
}
