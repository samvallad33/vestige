#[cfg(not(target_arch = "wasm32"))]
use crate::gpu_types::GpuStrataNode;

#[cfg(not(target_arch = "wasm32"))]
use super::MAX_SOLVER_NODES;

/// Real `CubeCL` (`#[cube(launch)]`) GPU parallel 4-Column Causal Bus spacing & track
/// anchor relaxation kernel compilable across `cubecl::wgpu::WgpuRuntime` backends.
#[allow(
    clippy::all,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    missing_docs,
    reason = "CubeCL #[cube(launch)] procedural macro generates internal launcher plumbing"
)]
pub mod gpu_cube_kernel {
    use cubecl::prelude::*;

    #[cube(launch)]
    pub fn cubecl_strata_repulsion_step(
        pos_xyz_col: &Array<f32>,
        out_xyz_col: &mut Array<f32>,
        node_count: usize,
        dt_step: f32,
    ) {
        let i = ABSOLUTE_POS;
        if i < node_count {
            let base = i * 4;
            let px = pos_xyz_col[base];
            let py = pos_xyz_col[base + 1];
            let pz = pos_xyz_col[base + 2];
            let col_x_target = pos_xyz_col[base + 3];

            let mut fx = 0.0f32;
            let mut fz = 0.0f32;

            for j in 0..node_count {
                if j != i {
                    let jb = j * 4;
                    let dx = px - pos_xyz_col[jb];
                    let dz = pz - pos_xyz_col[jb + 2];
                    let abs_dx = f32::abs(dx);
                    let abs_dz = f32::abs(dz);
                    let mut sign_z = 1.0f32;
                    if dz < 0.0f32 {
                        sign_z = -1.0f32;
                    }

                    // Intra-track 1D minimum-spacing repulsion (min_dz = 0.52)
                    if abs_dx < 0.16f32 && abs_dz < 0.52f32 {
                        fz += sign_z * (0.52f32 - abs_dz) * 2.10f32;
                    } else if abs_dx < 0.72f32 && abs_dz < 0.38f32 {
                        // Staggered sub-lane clearance (0.38)
                        fz += sign_z * (0.38f32 - abs_dz) * 1.45f32;
                    }
                }
            }

            // Column X track restoring spring toward col_x_target
            fx -= (px - col_x_target) * 2.40f32;

            out_xyz_col[base] = px + fx * dt_step;
            out_xyz_col[base + 1] = py;
            out_xyz_col[base + 2] = pz + fz * dt_step;
            out_xyz_col[base + 3] = col_x_target;
        }
    }
}

/// Execute one GPU `CubeCL` (`WgpuRuntime`) 4-column bus relaxation step over `nodes`
/// on native `wgpu` when `nodes.len() >= 16`. Returns `true` when executed on GPU.
#[cfg(not(target_arch = "wasm32"))]
pub fn execute_native_cubecl_bus_relaxation(
    client: &cubecl::prelude::ComputeClient<cubecl::wgpu::WgpuRuntime>,
    nodes: &mut [GpuStrataNode],
    dt_step: f32,
) -> bool {
    use cubecl::prelude::*;
    use gpu_cube_kernel::cubecl_strata_repulsion_step;

    let n = nodes.len().min(MAX_SOLVER_NODES);
    if n < 16 {
        return false;
    }

    let mut packed = [0.0_f32; MAX_SOLVER_NODES * 4];
    for (i, node) in nodes[..n].iter().enumerate() {
        let b = i * 4;
        packed[b] = node.pos_stability[0];
        packed[b + 1] = node.pos_stability[1];
        packed[b + 2] = node.pos_stability[2];
        // Preserve solved sub-lane X target (`COL_X[c]` or `COL_X[c] ± 0.28`)
        packed[b + 3] = node.target_retention[0];
    }

    let slice = &packed[..n * 4];
    let in_handle = client.create_from_slice(bytemuck::cast_slice(slice));
    let out_handle = client.empty(std::mem::size_of_val(slice));

    let shape = [n * 4];
    let strides = [1_usize];
    let in_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
        handle: &in_handle,
        strides: &strides,
        shape: &shape,
        elem_size: size_of::<f32>(),
        runtime: std::marker::PhantomData,
    };
    let out_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
        handle: &out_handle,
        strides: &strides,
        shape: &shape,
        elem_size: size_of::<f32>(),
        runtime: std::marker::PhantomData,
    };

    let groups_x = (n as u32).div_ceil(64);
    let launched = cubecl_strata_repulsion_step::launch::<cubecl::wgpu::WgpuRuntime>(
        client,
        CubeCount::Static(groups_x, 1, 1),
        CubeDim::new_1d(64),
        in_ref.as_array_arg(1),
        out_ref.as_array_arg(1),
        ScalarArg::new(n),
        ScalarArg::new(dt_step),
    );
    if launched.is_err() {
        return false;
    }

    let bytes = client.read_one(out_handle);
    if bytes.len() != std::mem::size_of_val(slice) {
        return false;
    }
    // Copies, so an unaligned readback buffer still decodes. The length was checked above.
    let out_floats: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes);
    let mut non_finite = 0usize;
    for (i, node) in nodes[..n].iter_mut().enumerate() {
        let b = i * 4;
        let nx = out_floats[b];
        let ny = out_floats[b + 1];
        let nz = out_floats[b + 2];
        if nx.is_finite() && ny.is_finite() && nz.is_finite() {
            node.pos_stability[0] = nx;
            node.pos_stability[1] = ny;
            node.pos_stability[2] = nz;
            if !node.is_live_birth() {
                node.target_retention[0] = nx;
                node.target_retention[1] = ny;
                node.target_retention[2] = nz;
            }
        } else {
            non_finite += 1;
        }
    }
    non_finite == 0
}
