//! Full-mode GPU ownership regression. Run explicitly with an Inkling-2-Mini pack and a free device.

use super::*;
use crate::inkling2::mtp::serve::{SpecOpts, SpecState};
use crate::inkling2::pack::Inkling2Pack;
use cudarc::driver::CudaDevice;

const CTX: usize = 4096;

fn init(dev: &Arc<CudaDevice>, dir: &Path, mtp: bool) -> Result<WorkerState> {
    let g = GpuModel::load(dir, dev)?;
    let ws = g.new_work()?;
    let pool = Some(KvVmm::new(Mode::Full, dev.ordinal(), None)?);
    let mut state = WorkerState { ws, lanes: Vec::new(), spec: None, vis: None, pool, g };
    state.lanes.push(state.g.new_lane_with_pool(CTX, state.pool.as_mut())?);
    state.g.bind_lanes(&mut state.ws, &state.lanes)?;
    if mtp {
        let pack = Inkling2Pack::open(dir)?;
        let opts = SpecOpts { force: true, max_drafts: 7 };
        state.spec = Some(SpecState::new(&state.g, &pack, &mut state.ws, 1, CTX, opts, state.pool.as_mut())?);
    }
    let bytes = (if mtp { 18 } else { 16 }) * CTX * 2048;
    let pool = state.pool.as_ref().unwrap();
    assert_eq!((pool.pool_bytes(), pool.mapped_bytes(), pool.reserved_bytes()), (bytes, bytes, bytes));
    Ok(state)
}

fn address(state: &WorkerState) -> u64 {
    let slot = state.g.cfg.is_sliding.iter().position(|sliding| !sliding).unwrap();
    state.lanes[0].kc[slot].ptr()
}

fn assert_mapping(dev: &Arc<CudaDevice>, addr: u64, mapped: bool) -> Result<()> {
    dev.bind_to_thread()?;
    unsafe {
        assert_eq!(sys::cuCtxSynchronize(), sys::CUresult::CUDA_SUCCESS);
        let mut handle = 0;
        let status = sys::cuMemRetainAllocationHandle(&mut handle, addr as usize as *mut std::ffi::c_void);
        if status == sys::CUresult::CUDA_SUCCESS {
            assert_eq!(sys::cuMemRelease(handle), sys::CUresult::CUDA_SUCCESS);
        }
        assert_eq!(status, if mapped { sys::CUresult::CUDA_SUCCESS } else { sys::CUresult::CUDA_ERROR_INVALID_VALUE });
    }
    Ok(())
}

#[test]
#[ignore = "GPU: requires GB10_TEST_MODEL_DIR and an otherwise idle device"]
fn full_pool_worker_cleanup() -> Result<()> {
    let path = std::env::var_os("GB10_TEST_MODEL_DIR").ok_or_else(|| anyhow!("set GB10_TEST_MODEL_DIR to a stock Inkling-2-Mini pack"))?;
    let dir = Path::new(&path);
    let dev = CudaDevice::new(0)?;

    // An error partway through boot after an earlier lane has reserved its planes.
    let mut state = init(&dev, dir, false)?;
    let addr = address(&state);
    assert_mapping(&dev, addr, true)?;
    state.pool.as_mut().unwrap().seal();
    let err = state.g.new_lane_with_pool(CTX, state.pool.as_mut()).err().expect("a second lane cannot reserve after seal");
    assert!(err.to_string().contains("reserve after seal"));
    drop(state);
    assert_mapping(&dev, addr, false)?;
    crate::reprintln!("partial boot failure: all VMM views released");

    let mut state = init(&dev, dir, true)?;
    let addr = address(&state);
    state.pool.as_mut().unwrap().seal();
    let (tx, rx) = channel();
    drop(tx);
    std::thread::spawn(move || worker(state, rx, Vec::new(), false, None)).join().expect("worker returned with the channel closed");
    assert_mapping(&dev, addr, false)?;
    crate::reprintln!("worker return: VMM views released");

    for panic_worker in [false, true] {
        let mut state = init(&dev, dir, true)?;
        let addr = address(&state);
        state.pool.as_mut().unwrap().seal();
        let thread = std::thread::spawn(move || -> Result<()> {
            let mut state = state;
            let prompt = [1u32; 16];
            state.g.forward(&mut state.ws, &[&state.lanes[0]], &[Seg { lane: 0, p0: 0, m: prompt.len() }], &prompt, &[])?;
            state.lanes[0].pos = prompt.len();
            state.g.decode_lanes(&mut state.ws, &state.lanes, &[(0, 1)], true)?;
            // No synchronization after enqueueing the graph. The state owner has to drain it.
            if panic_worker { panic!("injected worker panic"); }
            Err(anyhow!("injected worker error"))
        });
        if panic_worker {
            let panic = thread.join().expect_err("injected panic reached");
            assert_eq!(panic.downcast_ref::<&'static str>(), Some(&"injected worker panic"));
        } else {
            let err = thread.join().expect("worker returned an error").expect_err("injected error reached");
            assert_eq!(err.to_string(), "injected worker error");
        }
        assert_mapping(&dev, addr, false)?;
        crate::reprintln!("queued graph followed by worker {}: VMM views released", if panic_worker { "panic" } else { "error" });
    }
    Ok(())
}
