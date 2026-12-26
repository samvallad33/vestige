use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use vestige_telemetry::fnv1a_64;

use crate::gpu_types::{GpuCausalEdge, GpuStrataNode, ObservatoryUniforms};
use crate::live_bridge::{LiveBridge, MAX_EDGES, MAX_NODES};
use crate::shaders;

use super::{BlendMode, ObservatoryGpuCore, ResizableTargets};

impl ObservatoryGpuCore {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("observatory_uniforms"),
            size: size_of::<ObservatoryUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let node_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_nodes"),
            size: (MAX_NODES * size_of::<GpuStrataNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let edge_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_edges"),
            size: (MAX_EDGES * size_of::<GpuCausalEdge>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("observatory_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sky_mod = mk_mod("environment_sky.slang", shaders::ENVIRONMENT_SKY_WGSL);
        let strata_mod = mk_mod("strata_chladni.slang", shaders::STRATA_CHLADNI_WGSL);
        let edges_mod = mk_mod("causal_edges.slang", shaders::CAUSAL_EDGES_WGSL);
        let tonemap_mod = mk_mod("tonemap.slang", shaders::TONEMAP_WGSL);

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let sky_pipeline = make_render_pipeline(
            &device,
            "environment_sky",
            &sky_mod,
            hdr_fmt,
            BlendMode::Replace,
            Some((false, wgpu::CompareFunction::Always)),
        );
        let strata_pipeline = make_render_pipeline(
            &device,
            "strata_chladni",
            &strata_mod,
            hdr_fmt,
            BlendMode::Alpha,
            Some((true, wgpu::CompareFunction::LessEqual)),
        );
        // Standard alpha blending with LessEqual depth test so PCB traces never wash out into additive white soup!
        let edges_pipeline = make_render_pipeline(
            &device,
            "causal_edges",
            &edges_mod,
            hdr_fmt,
            BlendMode::Alpha,
            Some((false, wgpu::CompareFunction::LessEqual)),
        );
        let tonemap_pipeline = make_render_pipeline(
            &device,
            "tonemap",
            &tonemap_mod,
            target_format,
            BlendMode::Replace,
            None,
        );

        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let strata_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_bg"),
            layout: &strata_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: node_buf.as_entire_binding(),
                },
            ],
        });

        let edges_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("edges_bg"),
            layout: &edges_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: node_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: edge_buf.as_entire_binding(),
                },
            ],
        });

        let w = width.max(2);
        let h = height.max(2);
        let targets =
            create_resizable_targets(&device, w, h, &uniform_buf, &sampler, &tonemap_pipeline);

        #[cfg(not(target_arch = "wasm32"))]
        let cubecl_client = std::panic::catch_unwind(|| {
            use cubecl::Runtime;
            cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice)
        })
        .ok(); // SILENT-OK: optional GPU acceleration falls back to CPU layout

        Self {
            device,
            queue,
            width: w,
            height: h,
            uniform_buf,
            node_buf,
            edge_buf,
            sampler,
            sky_pipeline,
            sky_bg,
            strata_pipeline,
            strata_bg,
            edges_pipeline,
            edges_bg,
            tonemap_pipeline,
            targets,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_client,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_last_digest: 0,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_scratch: vec![bytemuck::Zeroable::zeroed(); MAX_NODES].into_boxed_slice(),
        }
    }

    /// Invoke GPU `CubeCL` (`WgpuRuntime`) 4-column bus relaxation directly on `nodes`
    /// when `nodes.len() >= 16` on native `wgpu`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn relax_nodes_with_cubecl(&self, nodes: &mut [GpuStrataNode], dt_step: f32) -> bool {
        if nodes.len() < 16 {
            return false;
        }
        let Some(client) = self.cubecl_client.as_ref() else {
            return false;
        };
        crate::cubecl_kernels::execute_native_cubecl_bus_relaxation(client, nodes, dt_step)
    }

    pub fn render_to_view(
        &mut self,
        swap_view: &wgpu::TextureView,
        bridge: &LiveBridge,
        width: u32,
        height: u32,
    ) {
        let w = width.max(2);
        let h = height.max(2);
        if self.width != w || self.height != h {
            self.width = w;
            self.height = h;
            self.targets = create_resizable_targets(
                &self.device,
                w,
                h,
                &self.uniform_buf,
                &self.sampler,
                &self.tonemap_pipeline,
            );
        }

        let n_nodes = bridge.node_count();
        let n_edges = bridge.edge_count();

        self.queue
            .write_buffer(&self.uniform_buf, 0, bridge.uniforms_bytes());

        if n_nodes > 0 {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let count_usize = n_nodes as usize;
                if count_usize >= 16 && self.cubecl_client.is_some() {
                    let raw_bytes = bridge.nodes_bytes();
                    let digest = fnv1a_64(raw_bytes);
                    if digest != self.cubecl_last_digest {
                        self.cubecl_scratch[..count_usize]
                            .copy_from_slice(&bridge.nodes()[..count_usize]);
                        if let Some(client) = self.cubecl_client.as_ref()
                            && crate::cubecl_kernels::execute_native_cubecl_bus_relaxation(
                                client,
                                &mut self.cubecl_scratch[..count_usize],
                                0.04,
                            )
                        {
                            self.cubecl_last_digest = digest;
                        }
                    }
                    self.queue.write_buffer(
                        &self.node_buf,
                        0,
                        bytemuck::cast_slice(&self.cubecl_scratch[..count_usize]),
                    );
                } else {
                    self.queue
                        .write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.queue
                    .write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
            }
        }

        if n_edges > 0 {
            self.queue
                .write_buffer(&self.edge_buf, 0, bridge.edges_bytes());
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("observatory_precision_encoder"),
            });

        // 1. HDR 2.5D CAD Lithography Workplane + Extruded Logic Slabs + 45-Degree Octilinear PCB Traces
        {
            let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.00273,
                            g: 0.00334,
                            b: 0.00425,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // 1a. 4-Column Oxide / CAD Architectural Lithography Workplane
            hdr_pass.set_pipeline(&self.sky_pipeline);
            hdr_pass.set_bind_group(0, &self.sky_bg, &[]);
            hdr_pass.draw(0..3, 0..1);

            // 1b. 42-vertex 2.5D Extruded Chamfered Logic Slabs & Gate Monoliths (0 when empty!)
            if n_nodes > 0 {
                hdr_pass.set_pipeline(&self.strata_pipeline);
                hdr_pass.set_bind_group(0, &self.strata_bg, &[]);
                hdr_pass.draw(0..96, 0..n_nodes);
            }

            // 1c. 18-vertex (3-segment) 45-Degree Octilinear PCB Traces (0 when empty!)
            if n_edges > 0 && n_nodes > 0 {
                hdr_pass.set_pipeline(&self.edges_pipeline);
                hdr_pass.set_bind_group(0, &self.edges_bg, &[]);
                hdr_pass.draw(0..18, 0..n_edges);
            }
        }

        // 2. Clean Neutral AgX Optical Composite + 1-LSB IGN Dithering
        {
            let mut tm_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("agx_tonemap_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: swap_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            tm_pass.set_pipeline(&self.tonemap_pipeline);
            tm_pass.set_bind_group(0, &self.targets.tonemap_bg, &[]);
            tm_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn create_resizable_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    uniform_buf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    tonemap_pipeline: &wgpu::RenderPipeline,
) -> ResizableTargets {
    let w = width.max(2);
    let h = height.max(2);

    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("observatory_hdr_scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_scene_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("observatory_depth32f"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap_bg"),
        layout: &tonemap_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    ResizableTargets {
        hdr_scene_view,
        depth_view,
        tonemap_bg,
    }
}

fn make_render_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend_mode: BlendMode,
    depth: Option<(bool, wgpu::CompareFunction)>,
) -> wgpu::RenderPipeline {
    let blend = match blend_mode {
        BlendMode::Replace => Some(wgpu::BlendState::REPLACE),
        BlendMode::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
    };

    let depth_stencil = depth.map(|(write_enabled, compare)| wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: write_enabled,
        depth_compare: compare,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
