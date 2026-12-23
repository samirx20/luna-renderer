//! Compiles Luna's kernels beside the program that draws (kernel_helper.rs starts it and says why): the engine's own DLL,
//! from this program's folder, does the work, so the shaders and the disk cache's key are the drawing program's.

use std::os::raw::c_char;

fn main() {
    let mut args = std::env::args().skip(1).map(|a| std::ffi::CString::new(a).ok());
    let (card, key) = (args.next().flatten(), args.next().flatten());
    let (Some(card), Some(key)) = (card, key) else {
        eprintln!("luna_kernels is started by Rostrum 3D: luna_kernels <card> <cache key>");
        std::process::exit(2);
    };
    let name = libloading::library_filename("rostrum_rt");
    let dll = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join(name))).unwrap_or_default();
    // SAFETY: Rostrum's own DLL, beside this program; the function's signature is lib.rs's
    let code = unsafe {
        libloading::Library::new(&dll).map_err(|e| e.to_string()).and_then(|lib| {
            let work: libloading::Symbol<unsafe extern "C" fn(*const c_char, *const c_char) -> i32> =
                lib.get(b"rt_kernel_helper\0").map_err(|e| e.to_string())?;
            let code = work(card.as_ptr(), key.as_ptr());
            std::mem::forget(lib); // (its threads may still run)
            Ok(code)
        })
    };
    std::process::exit(code.unwrap_or_else(|e| {
        println!("off {}: {e}", dll.display());
        1
    }));
}
