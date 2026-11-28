# Fields and media

```@meta
CurrentModule = FPSS
```

A field is stored in Fourier space over its first two dimensions, the periodic transverse
grid of steps `ds`, and its further dimensions hold independent fields, solved together.
Lengths are in any unit, the same for the grid steps, the wavelength and the thicknesses.
Scalar media are given by their refractive index, vectorial media by their permittivity.

## Fields

```@docs
AbstractField
ScalarWaveField
VectorialField
ScalarField
```

## Directions

```@docs
Direction
Forward
Backward
isforward
isbackward
```

## Modes of homogeneous media

```@docs
MediumModes
ScalarMediumModes
VectorialMediumModes
split_field
electric_field
power
normalize_power!
poynting_flux
normalize_poynting!
```

## Fresnel coefficients

```@docs
compute_fresnel
transmission
reflection
```

## FFT plans

```@docs
make_fft_plans
fft_plan
bfft_plan
```
