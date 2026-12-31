//! Native D3D12 pipeline libraries. Hash fields, never descriptor padding or pointers.
use super::pipeline_desc::RenderPipelineStateStreamDesc;
use alloc::{sync::Arc, vec, vec::Vec};
use parking_lot::{Mutex, RwLock};
use sha2::{Digest, Sha256};
use windows::{
    core::{Interface, Result, PCWSTR},
    Win32::{
        Foundation::E_INVALIDARG,
        Graphics::{Direct3D12::*, Dxgi},
    },
};

pub(super) fn validation_key(device: &super::Device) -> Option<[u8; 16]> {
    let adapter = &device.shared.adapter;
    let d = unsafe { adapter.GetDesc2() }.ok()?;
    let version = unsafe { adapter.CheckInterfaceSupport(&Dxgi::IDXGIDevice::IID) }.ok()?;
    let mut hash = Sha256::new();
    hash.update(b"trackpaint-d3d12-pipeline-library-v1");
    for v in [d.VendorId, d.DeviceId, d.SubSysId, d.Revision] {
        hash.update(v.to_le_bytes());
    }
    hash.update(version.to_le_bytes());
    Some(hash.finalize()[..16].try_into().unwrap())
}

#[derive(Debug)]
pub struct PipelineCache(Option<Arc<Dx12PipelineCacheInner>>);

#[derive(Debug)]
struct Dx12PipelineCacheInner {
    library: ID3D12PipelineLibrary,
    // CreatePipelineLibrary borrows the initial blob. Declaration order releases
    // the COM object before this allocation, which must never be resized.
    _backing: Vec<u8>,
    dirty: RwLock<bool>,
    // D3D12 requires callers to serialize loads of the SAME PSO. Stripe by digest.
    loads: [Mutex<()>; 64],
}

impl PipelineCache {
    pub(super) fn disabled() -> Self {
        Self(None)
    }

    pub(super) fn new(device: &ID3D12Device, data: Option<&[u8]>) -> Self {
        let Ok(device) = device.cast::<ID3D12Device1>() else {
            return Self(None);
        };
        let mut backing = data.unwrap_or_default().to_vec();
        let library = loop {
            match unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(&backing) } {
                Ok(lib) => break lib,
                Err(e) if !backing.is_empty() => {
                    log::warn!("Discarding rejected D3D12 pipeline library: {e}");
                    backing = Vec::new();
                }
                Err(e) => {
                    log::warn!("D3D12 pipeline library unavailable: {e}");
                    return Self(None);
                }
            }
        };
        Self(Some(Arc::new(Dx12PipelineCacheInner {
            library,
            _backing: backing,
            dirty: RwLock::new(false),
            loads: core::array::from_fn(|_| Mutex::new(())),
        })))
    }

    pub(super) fn data(&self) -> Option<Vec<u8>> {
        let inner = self.0.as_ref()?;
        let mut dirty = inner.dirty.write();
        let mut buf = vec![0; unsafe { inner.library.GetSerializedSize() }];
        unsafe { inner.library.Serialize(&mut buf) }
            .map_err(|e| log::warn!("D3D12 pipeline serialization: {e}"))
            .ok()?;
        *dirty = false;
        Some(buf)
    }
}

type Pso = ID3D12PipelineState;
pub(super) fn cached(
    cache: Option<&PipelineCache>,
    counters: &wgt::HalCounters,
    key: impl FnOnce() -> [u8; 32],
    load: impl FnOnce(&ID3D12PipelineLibrary, PCWSTR) -> Result<Pso>,
    create: impl FnOnce() -> Result<Pso>,
) -> Result<Pso> {
    let Some(inner) = cache.and_then(|c| c.0.as_ref()) else {
        return create();
    };
    let key = key();
    let wide = name(key);
    let name = PCWSTR(wide.as_ptr());
    {
        let _same = inner.loads[key[0] as usize % inner.loads.len()].lock();
        let _read = inner.dirty.read();
        if let Ok(pso) = load(&inner.library, name) {
            counters.archive_hits.add(1);
            return Ok(pso);
        }
    }
    let pso = create()?;
    let mut dirty = inner.dirty.write();
    match unsafe { inner.library.StorePipeline(name, &pso) } {
        Ok(()) => *dirty = true,
        Err(e) if e.code() == E_INVALIDARG => {} // duplicate after a racing compile
        Err(e) => log::warn!("D3D12 StorePipeline failed: {e}"),
    }
    drop(dirty);
    counters.archive_misses.add(1);
    Ok(pso)
}

fn name(key: [u8; 32]) -> [u16; 68] {
    let mut out = [0; 68];
    out[..3].copy_from_slice(&[116, 112, 95]);
    let hex = b"0123456789abcdef";
    for (i, b) in key.into_iter().enumerate() {
        out[3 + i * 2] = hex[(b >> 4) as usize] as u16;
        out[4 + i * 2] = hex[(b & 15) as usize] as u16;
    }
    out
}

// SAFETY: the calling pipeline constructor retains each shader blob through lookup.
unsafe fn shader(hash: &mut Sha256, code: D3D12_SHADER_BYTECODE) {
    hash.update((code.BytecodeLength as u64).to_le_bytes());
    if code.BytecodeLength != 0 {
        hash.update(unsafe {
            core::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength)
        });
    }
}

pub(super) unsafe fn compute(root: [u8; 32], d: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> [u8; 32] {
    let mut h = Sha256::new().chain_update(b"compute").chain_update(root);
    unsafe { shader(&mut h, d.CS) };
    h.update(d.NodeMask.to_le_bytes());
    h.update(d.Flags.0.to_le_bytes());
    h.finalize().into()
}

pub(super) unsafe fn graphics(
    root: [u8; 32],
    d: &RenderPipelineStateStreamDesc<'_>,
    inputs: &[D3D12_INPUT_ELEMENT_DESC],
    views: &[D3D12_VIEW_INSTANCE_LOCATION],
) -> [u8; 32] {
    let mut h = Sha256::new().chain_update(b"graphics").chain_update(root);
    for code in [
        d.vertex_shader,
        d.pixel_shader,
        d.task_shader,
        d.mesh_shader,
    ] {
        unsafe { shader(&mut h, code) };
    }
    macro_rules! fields { ($($v:expr),* $(,)?)=>{$(h.update(($v).to_le_bytes());)*}; }
    let r = d.rasterizer_state;
    fields!(
        r.FillMode.0,
        r.CullMode.0,
        r.FrontCounterClockwise.0,
        r.DepthBias,
        r.DepthBiasClamp,
        r.SlopeScaledDepthBias,
        r.DepthClipEnable.0,
        r.MultisampleEnable.0,
        r.AntialiasedLineEnable.0,
        r.ForcedSampleCount,
        r.ConservativeRaster.0
    );
    fields!(
        d.blend_state.AlphaToCoverageEnable.0,
        d.blend_state.IndependentBlendEnable.0
    );
    for b in d.blend_state.RenderTarget {
        fields!(
            b.BlendEnable.0,
            b.LogicOpEnable.0,
            b.SrcBlend.0,
            b.DestBlend.0,
            b.BlendOp.0,
            b.SrcBlendAlpha.0,
            b.DestBlendAlpha.0,
            b.BlendOpAlpha.0,
            b.LogicOp.0,
            b.RenderTargetWriteMask
        );
    }
    let z = d.depth_stencil_state;
    fields!(
        z.DepthEnable.0,
        z.DepthWriteMask.0,
        z.DepthFunc.0,
        z.StencilEnable.0,
        z.StencilReadMask,
        z.StencilWriteMask
    );
    for face in [z.FrontFace, z.BackFace] {
        fields!(
            face.StencilFailOp.0,
            face.StencilDepthFailOp.0,
            face.StencilPassOp.0,
            face.StencilFunc.0
        );
    }
    fields!(
        d.sample_mask,
        d.sample_desc.Count,
        d.sample_desc.Quality,
        d.primitive_topology_type.0,
        d.index_buffer_strip_cut_value.0,
        d.rtv_formats.NumRenderTargets,
        d.dsv_format.0,
        d.node_mask,
        d.flags.0
    );
    for format in d.rtv_formats.RTFormats {
        fields!(format.0);
    }
    fields!(inputs.len() as u32);
    for i in inputs {
        // All semantics point to the static NUL-terminated Naga location name.
        h.update(unsafe { i.SemanticName.as_bytes() });
        h.update([0]);
        fields!(
            i.SemanticIndex,
            i.Format.0,
            i.InputSlot,
            i.AlignedByteOffset,
            i.InputSlotClass.0,
            i.InstanceDataStepRate
        );
    }
    fields!(
        views.len() as u32,
        d.view_instancing.map_or(0, |v| v.Flags.0)
    );
    for v in views {
        fields!(v.ViewportArrayIndex, v.RenderTargetArrayIndex);
    }
    h.finalize().into()
}

#[test]
fn compute_identity() {
    let key = |root, bytes: &[u8], node| {
        let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            NodeMask: node,
            ..Default::default()
        };
        unsafe { compute(root, &d) }
    };
    let a = key([0; 32], b"cs", 0);
    assert_eq!(a, key([0; 32], &b"cs".to_vec(), 0));
    assert_ne!(a, key([1; 32], b"cs", 0));
    assert_ne!(a, key([0; 32], b"ct", 0));
    assert_ne!(a, key([0; 32], b"cs", 1));
    assert_eq!(name(a)[67], 0);
}
