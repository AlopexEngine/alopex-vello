// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Opt-in linear FP16 fine rasterization.

use std::num::NonZeroUsize;

use anyhow::{Result, bail};
use vello::kurbo::{Affine, Rect};
use vello::peniko::{
    color::{AlphaColor, LinearSrgb},
    Color, Fill,
};
use vello::util::block_on_wgpu;
use vello::wgpu::{
    BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d, MapMode,
    TexelCopyBufferInfo, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use vello::{
    AaConfig, AaSupport, RenderOutputFormat, RenderParams, Renderer, RendererOptions, Scene,
    util::RenderContext,
};

fn read_f16_red(bytes: &[u8], width: u32, x: u32, y: u32) -> f32 {
    let row = (width * 8).next_multiple_of(256) as usize;
    let i = y as usize * row + x as usize * 8;
    let bits = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    if bits == 0 {
        return 0.0;
    }
    (1.0 + f32::from(bits & 1023) / 1024.0) * 2_f32.powi(i32::from(bits >> 10) - 15)
}

#[test]
fn linear_hdr_solid_writes_extended_range() -> Result<()> {
    let mut context = RenderContext::new();
    let device_id = pollster::block_on(context.device(None)).expect("No compatible device");
    let device_handle = &mut context.devices[device_id];
    let device = &device_handle.device;
    let queue = &device_handle.queue;

    let mut renderer = Renderer::new(
        device,
        RendererOptions {
            use_cpu: false,
            num_init_threads: NonZeroUsize::new(1),
            antialiasing_support: AaSupport::area_only(),
            pipeline_cache: None,
            support_linear_hdr: true,
        },
    )
    .map_err(|e| anyhow::anyhow!("renderer create failed: {e}"))?;

    let mut scene = Scene::new();
    // Scene brushes are sRGB-tagged; start from linear 4 and convert like Alopex hosts.
    let paint: Color = AlphaColor::<LinearSrgb>::new([4.0, 0.0, 0.0, 1.0]).convert();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        paint,
        None,
        &Rect::new(0.0, 0.0, 8.0, 8.0),
    );

    let width = 8u32;
    let height = 8u32;
    let target = device.create_texture(&TextureDescriptor {
        label: Some("hdr target"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    renderer.render_to_texture(
        device,
        queue,
        &scene,
        &target.create_view(&Default::default()),
        &RenderParams {
            base_color: Color::BLACK,
            width,
            height,
            antialiasing_method: AaConfig::Area,
            output: RenderOutputFormat::LinearRgba16Float,
        },
    )?;

    let padded = (width * 8).next_multiple_of(256);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("hdr readback"),
        size: u64::from(padded) * u64::from(height),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: vello::wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: None,
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(MapMode::Read, move |v| sender.send(v).unwrap());
    if let Some(result) = block_on_wgpu(device, receiver.receive()) {
        result?;
    } else {
        bail!("channel closed");
    }
    let data = slice.get_mapped_range().unwrap();
    let red = read_f16_red(&data, width, 3, 3);
    assert!(
        (red - 4.0).abs() < 0.05,
        "expected linear red ≈ 4.0, got {red}"
    );
    Ok(())
}

#[test]
fn default_renderer_rejects_linear_hdr_without_option() -> Result<()> {
    let mut context = RenderContext::new();
    let device_id = pollster::block_on(context.device(None)).expect("No compatible device");
    let device_handle = &mut context.devices[device_id];
    let device = &device_handle.device;
    let queue = &device_handle.queue;

    let mut renderer = Renderer::new(
        device,
        RendererOptions {
            use_cpu: false,
            num_init_threads: NonZeroUsize::new(1),
            antialiasing_support: AaSupport::area_only(),
            pipeline_cache: None,
            support_linear_hdr: false,
        },
    )
    .map_err(|e| anyhow::anyhow!("renderer create failed: {e}"))?;

    let target = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let err = renderer
        .render_to_texture(
            device,
            queue,
            &Scene::new(),
            &target.create_view(&Default::default()),
            &RenderParams {
                base_color: Color::BLACK,
                width: 4,
                height: 4,
                antialiasing_method: AaConfig::Area,
                output: RenderOutputFormat::LinearRgba16Float,
            },
        )
        .expect_err("HDR output requires support_linear_hdr");
    assert!(err.to_string().contains("support_linear_hdr"));
    Ok(())
}
