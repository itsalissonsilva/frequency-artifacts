# Images and attribution

I used the test archive from [CNNDetection](https://peterwang512.github.io/CNNDetection/), released by Sheng-Yu Wang, Oliver Wang, Richard Zhang, Andrew Owens and Alexei A. Efros with their CVPR 2020 paper [CNN-generated images are surprisingly easy to spot... for now](https://arxiv.org/abs/1912.11035). I made my own training and evaluation sets from this archive, so the numbers here cannot be compared directly with the authors' benchmark.

The source is `CNN_synth_testset.zip` at [revision f287cf3](https://huggingface.co/datasets/sywang/CNNDetection/tree/f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2). The [dataset card](https://huggingface.co/datasets/sywang/CNNDetection) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). I share the derived data in `results/` and the illustrations in `figures/` under the same license. Please credit the authors and this analysis, link to the license and identify any changes when sharing these materials for noncommercial use. The scripts keep the selected parts of the archive in a local cache.

## How I selected the images

Each subject in the ProGAN folders contributed 200 photographs and 200 generated images. For the first six subjects I sorted the members of each class by the SHA-256 digest of the UTF-8 string `fft-v1/` followed by the full archive member name, then assigned the first 120 to training, the next 40 to validation and the remaining 40 to the initial test. I kept all encodings of an image in the same group.

| Subjects | Photographs | Generated | Use |
|---|---:|---:|---|
| Airplane, bird, boat, bus, cow and dog | 1,200 | 1,200 | 1,440 training, 480 validation and 480 test images |
| Cat | 200 | 600 | ProGAN, StyleGAN and StyleGAN2 |
| Horse | 200 | 400 | ProGAN and StyleGAN2 |
| Bicycle and chair | 400 | 400 | Check of the two periodic classifiers |
| Car, sheep, sofa and train | 800 | 800 | Comparison of the frequency maps on new subjects |

Within each subject and class folder I took the first 200 PNGs in archive order. This choice makes the selection reproducible, although any ordering of the files by the authors could also affect the sample. I used the same photographs in each comparison of cats, and did the same for horses. Adding up the denominators of these comparisons would count some photographs more than once.

I used the results on the first 3,800 images when deciding which frequencies to keep. I selected the bicycle and chair images after fixing the two periodic classifiers, and reserved the last four subjects for the comparison with the transformer. No image from those four subjects entered the computation of training means, the choice of checkpoint or the choice of cutoff.

## From image files to scores

`fetch.py` reads the ZIP directory and requests the byte ranges containing the selected files. It checks each ZIP member's CRC on extraction and records a SHA-256 digest of the PNG file in the local cache. The `pixel_sha256` column in the score files refers to a different digest, computed on the decoded grayscale pixels. All 6,200 originals were 256 × 256 pixels and had distinct grayscale digests. Near duplicates could still be present.

Each CSV identifies the image by its relative archive path. Label 1 denotes a generated image and label 0 a photograph. For the compression experiments I re-encoded each original separately with Pillow using RGB input and 4:2:0 subsampling, then decoded the JPEG before extracting features. I saved the predictions to 12 significant digits and computed the original metrics before rounding. In the baseline reports, key `0` refers to the original PNG.

## Apple illustrations

I selected two additional images from the CycleGAN folders of the same archive for the figures. Neither image enters the experiments.

| Figure | Archive member |
|---|---|
| [Photograph](figures/frequency-apple-photo.png) | `cyclegan/apple/0_real/n07740461_13931_real.png` |
| [CycleGAN output](figures/frequency-fruit.png) | `cyclegan/apple/1_fake/n07749192_11610_fake.png` |

I chose the photograph for its similar framing. The input to [CycleGAN](https://arxiv.org/abs/1703.10593) was a separate photograph of oranges. In each figure I placed the color image beside the log magnitude of its grayscale Fourier transform, without applying a window. Both plots use the same display limits, from 2.5 to 13, with spatial frequencies in cycles per pixel.
