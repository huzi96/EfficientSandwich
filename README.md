# Efficient Sandwiched VVC Codec

A neural preprocessing and postprocessing framework for VVC (Versatile Video Coding) that implements a "sandwich" architecture: neural preprocessing → VVC compression → neural postprocessing.

## Publication

This code corresponds to the following publication:

**Yueyu Hu, Chenhao Zhang, Onur G. Guleryuz, Debargha Mukherjee, and Yao Wang.** "Standard compliant video coding using low complexity, switchable neural wrappers", *IEEE ICIP, 2024*.

**Paper**: https://arxiv.org/abs/2407.07395

## Overview

This script implements an asymmetric learned compression system that:
1. **Preprocesses** high-resolution YUV 4:2:0 video using a UNet-based neural network to generate a compact bottleneck representation
2. **Compresses** the bottleneck using VVC (H.266) codec at different QP values
3. **Postprocesses** the decoded bottleneck to reconstruct high-resolution video using a learned upsampling network

The architecture is asymmetric with a heavy encoder and lighter decoder, designed for applications where encoding complexity is less critical than decoding efficiency.

## Requirements

### Software Dependencies

- Python
- PyTorch
- NumPy
- VVenC (VVC encoder binary: `vvencapp`)
- VVdeC (VVC decoder binary: `vvdecapp`)

### Hardware

- CUDA-compatible GPU (recommended)
- CPU fallback supported

## Installation

1. Install Python dependencies.

2. Download model weights using Git LFS:
   ```bash
   git lfs install
   git lfs pull
   ```
   This will download the pretrained weights (`model_weight_x2.pt`) from the repository.

3. Download and install VVC codec binaries:
   - VVenC: https://github.com/fraunhoferhhi/vvenc
   - VVdeC: https://github.com/fraunhoferhhi/vvdec

4. Ensure `vvencapp` and `vvdecapp` are in the current directory or system PATH

## Usage

### Basic Command

```bash
python standalone_sandwiched_vvc.py \
    --hr /path/to/input.yuv \
    --num_frames 120 \
    --bottleneck_fn output_bottleneck.yuv \
    --recon_fn output_reconstruction.yuv \
    --resume model_weights.pt \
    --bit_depth 8 \
    --bottleneck_bit_depth 10
```

### Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--hr` | str | `./Bosphorus_3840x2160_120F.yuv` | Path to high-resolution input YUV file (4:2:0) |
| `--num_frames` | int | `120` | Number of frames to process |
| `--bottleneck_fn` | str | `Bosphorus_1920x1080_120F_bottleneck.yuv` | Output path for bottleneck YUV file |
| `--recon_fn` | str | `Bosphorus_3840x2160_120F_recon.yuv` | Output path for reconstructed YUV file |
| `--resume` | str | `model_weight_x2.pt` | Path to pretrained model weights (required) |
| `--K` | int | `8` | Padding size for postprocessor (must be divisible) |
| `--bottleneck_bit_depth` | int | `10` | Bit depth for bottleneck (8 or 10) |
| `--bit_depth` | int | `8` | Bit depth for input/output video (8 or 10) |
| `--bottleneck420` | bool | `True` | Use YUV 4:2:0 for bottleneck |

### Input Format

- **Resolution**: 3840x2160 (4K UHD)
- **Format**: YUV 4:2:0 planar
- **Bit depth**: 8-bit (uint8) or 10-bit (int16)
- **File format**: Raw YUV binary file

### Output Files

1. **Bottleneck YUV** (`{bottleneck_fn}`): Preprocessed representation at half resolution
2. **Compressed bitstreams** (`{bottleneck_fn}_qp{QP}.266`): VVC-encoded bottleneck at various QP values
3. **Decoded bottleneck** (`{bottleneck_fn}_qp{QP}.yuv`): VVC-decoded bottleneck
4. **Reconstruction** (`{recon_fn}`): Final reconstructed video at original resolution
5. **Results** (`result.npy`): NumPy array containing QP, PSNR-Y, PSNR-U, PSNR-V, and bitstream size

## Performance Metrics

The script automatically computes and reports:
- **PSNR-Y**: Peak Signal-to-Noise Ratio for luma channel
- **PSNR-U**: Peak Signal-to-Noise Ratio for U chroma channel  
- **PSNR-V**: Peak Signal-to-Noise Ratio for V chroma channel
- **Bitstream size**: Total bytes for compressed bitstream
- **Rate-distortion data**: Saved to `result.npy`

## Example

```bash
python standalone_sandwiched_vvc.py \
    --hr ./Bosphorus_3840x2160_120F.yuv \
    --num_frames 120 \
    --bottleneck_fn bottleneck.yuv \
    --recon_fn recon.yuv \
    --resume ./model_weight_x2.pt \
    --bottleneck_bit_depth 10 \
    --bit_depth 8
```

This will:
1. Process 120 frames from the Bosphorus video sequence
2. Generate bottleneck representations at half resolution
3. Compress the bottleneck using VVC at QP 37 and 42
4. Reconstruct the video at original 4K resolution
5. Save rate-distortion results to `result.npy`

## Limitations

- Input must be 3840x2160 resolution (modify code for other resolutions)
- Requires VVC codec binaries in current directory or PATH
- 10-bit processing requires VVC support for 10-bit 4:2:0
- 8-bit 4:2:0 not supported by VVC in current implementation
- YUV 4:4:4 not supported by VVC in current implementation

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{hu2024standard,
  title={Standard compliant video coding using low complexity, switchable neural wrappers},
  author={Hu, Yueyu and Zhang, Chenhao and Guleryuz, Onur G and Mukherjee, Debargha and Wang, Yao},
  booktitle={IEEE International Conference on Image Processing (ICIP)},
  year={2024}
}
```

## License

This repository follows the BSD license.
