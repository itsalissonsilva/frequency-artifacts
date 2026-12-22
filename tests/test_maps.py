"""Check the spectra against simple images and an independent Fourier transform."""

import unittest

import numpy as np

from edges import FREQUENCIES, folded, periodic_mask
from extract import features
from spectral import spectral_image


class FrequencyMaps(unittest.TestCase):
    def test_uniform_image_has_no_contrast_or_nonzero_frequencies(self):
        image = np.full((256, 256, 3), 64, dtype=np.uint8)
        maps = spectral_image(image)
        self.assertEqual(maps.shape, (33, 16, 16))
        self.assertEqual(maps.dtype, np.float32)
        np.testing.assert_array_equal(maps, 0)
        np.testing.assert_array_equal(folded(image[:, :, 0]), 0)
        profile, spectrum = features(image[:, :, 0])
        self.assertEqual(profile.shape, (127 + 256,))
        self.assertEqual(spectrum.shape, (256, 256))
        np.testing.assert_allclose(profile, 0, atol=1e-10)

    def test_stripe_direction_and_phase(self):
        # The absolute difference peaks at positions 3, 7, 11 and 15 within each period.
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[:, :, 0] = ((np.arange(256) % 8) < 4) * 255
        amplitude = np.log1p(1000)
        for rgb, channels, position in (
            (image, [0, 1], (0, 4)),
            (image.transpose(1, 0, 2), [3, 4], (4, 0)),
        ):
            with self.subTest(position=position):
                maps = spectral_image(rgb)
                y, x = position
                # A quarter cycle per pixel gives a phase of +pi/2 at these offsets.
                np.testing.assert_allclose(maps[channels, y, x], amplitude, rtol=1e-6)
                np.testing.assert_allclose(maps[9:18][channels, y, x], 0, atol=1e-6)
                np.testing.assert_allclose(maps[18:27][channels, y, x], amplitude, rtol=1e-6)
                np.testing.assert_array_equal(maps[:, 0, 0], 0)
                np.testing.assert_array_equal(maps[[2, 5, 6, 7, 8]], 0)

    def test_dct_of_one_blue_pixel(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[0, 0, 2] = 128
        maps = spectral_image(image)

        # Only one of the 256 blocks contributes. Evaluate its cosine basis at pixel zero.
        basis = np.cos(np.pi * np.arange(16) / 32) * np.sqrt(2 / 16)
        basis[0] = 1 / np.sqrt(16)
        planes = np.array([0.114, 0.0, 1.0]) * 128
        coefficients = planes[:, None, None] * np.outer(basis, basis)
        coefficients[:, 0, 0] = 0
        np.testing.assert_allclose(maps[27:30], np.log1p(coefficients) / 256, atol=1e-8)
        np.testing.assert_allclose(maps[30:33], np.log1p(coefficients / 256), atol=1e-7)

    def test_folding_matches_the_full_transform(self):
        gray = np.random.default_rng(42).integers(0, 256, (256, 256), dtype=np.uint8)
        crop = gray[8:249, 8:249].astype(float)
        dx = np.diff(crop, axis=1)
        dy = np.diff(crop, axis=0)
        contrast = np.abs([dx[:-1], dy[:, :-1], np.diff(dx, axis=0)])
        full = np.abs(np.fft.fft2(contrast))

        # Frequencies k/16 occur at bin 15*k in the 240-pixel transform.
        y, x = FREQUENCIES.T * 15
        expected = np.log1p(1000 * full[:, y, x] / full[:, 0, 0, None])
        np.testing.assert_allclose(folded(gray), expected.ravel(), atol=1e-11)
        mask = periodic_mask().reshape(3, -1)
        self.assertEqual(mask.sum(), 45)
        for keep in mask:
            modes = {tuple(pair) for pair in FREQUENCIES[keep]}
            self.assertEqual(
                modes,
                {(0, k) for k in (1, 2, 4, 8)}
                | {(k, 0) for k in (1, 2, 4, 8)}
                | {(k, k) for k in (1, 2, 4, 8)}
                | {(k, 16 - k) for k in (1, 2, 4)},
            )
