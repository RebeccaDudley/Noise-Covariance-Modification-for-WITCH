# Noise-Covariance-Modification-for-WITCH

## ACT split and coadd cutouts

The checked-in A3016–A3017 cutouts use the [ACT DR6.02 standard maps](https://lambda.gsfc.nasa.gov/product/act/act_dr6.02/act_dr6.02_maps_standard_get.html).
Use the `AA_night` four-way `map_srcfree` and `ivar` products for the matching
array, frequency, and split or coadd. WITCH uses the Stokes I plane of the
source-subtracted maps.

The checked-in PA5 f090 and PA4 f150 cutouts use the box below, which
covers every 2° cluster and background tile in both covariance configs.
If you move the background centers, update the bounds to cover their full
tiles. When regenerating, use the same box for every split and coadd map
and inverse-variance product, and keep the output filenames in
`base_A3016-3017.yaml`.

```sh
python generate_act_cutouts.py --box 33.24 -44.09 39.45 -39.93 --temperature-only \
  --product /path/to/act_dr6.02_std_AA_night_pa5_f090_4way_coadd_map_srcfree.fits \
    "ACT_splits+coadds/pa5_f090/act_cut_cmb_night_pa5_f090_3pass_4way_coadd_map_srcfree.fits" \
  --product /path/to/act_dr6.02_std_AA_night_pa5_f090_4way_coadd_ivar.fits \
    "ACT_splits+coadds/pa5_f090/act_cut_cmb_night_pa5_f090_3pass_4way_coadd_ivar.fits"
```

Add `--overwrite` to replace existing cutouts. The script crops on the source
pixel grid and writes the adjusted celestial WCS. A thumbnail whose FITS
footprint is centered on (0°, 0°) cannot be used as the source for this field.

Regenerate the covariance arrays after replacing the inputs.
`covariance_regions.cluster.width` sets the cluster box width in degrees
of RA and Dec on the first covariance dataset's coadd grid. The supplied
A3016–A3017 configs use 2.0° before pixel rounding. Each even
axis is shortened by one pixel so the tile has a central pixel. Background
and sampled tiles use the same odd dimensions.

The four background tiles sit in pairs on either side of the cluster, with
at least 0.05° of separation along RA or Dec before pixel rounding. Edit
their sky coordinates in `covariance_A3016-3017.yaml` and run
`python generate_covariance_yaml.py` to update the generated config.
When fitting, use the same odd tile geometry for the data and the covariance.

`apod_pix` requests a cosine taper width per edge in pixels. The covariance
calculation caps it at one quarter of the shorter tile axis, rounded down.
For example, a request for 20 pixels on a 23 × 23 tile uses 5 pixels per edge.

```sh
python cov_maker.py --config covariance_A3016-3017.yaml --cov covariances
```

For the total covariance files written by `cov_maker.py`, `smooth_total`
smooths each Fourier spectrum relative to the radial auto-power profiles
of its two bands. The Gaussian wraps around the FFT grid and skips the
zero mode when averaging. `smooth_total_pix` remains the Gaussian width
in Fourier pixels.
