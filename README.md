# I2Pack

Official repository for **Learning to Pack Objects with Human Intuition: Tree-Based Planning for Generalizable Robotic Packing** (AAAI 2027).

[Project page](https://kwpoon.github.io/I2Pack/) · [Paper (extended version)](https://kwpoon.github.io/I2Pack/AAAI27_HI_Pack%20%2841%29.pdf) · [Dataset](https://drive.google.com/file/d/1iTPi-63smbNX3Aqw7QbGNJOHnUY49utO/view?usp=sharing)

## Overview

I2Pack helps robots pack unfamiliar objects by planning several placements ahead. Gen-Check proposes a packing order and spatial relations, such as which objects can nest inside others. PPN++ scores candidate placements, and a tree search compares alternative sequences to find a compact arrangement.

![I2Pack framework showing Gen-Check, PPN++, and the packing tree](overview.png)

## Dataset

We use the [processed shapes and annotations](https://drive.google.com/file/d/1iTPi-63smbNX3Aqw7QbGNJOHnUY49utO/view?usp=sharing) from [OPA-Pack](https://github.com/kwpoon/OPA-Pack). Of the provided object annotations, I2Pack uses only category labels. It does not use any other annotated object properties.

## Results
The released experimental logs in ./results correspond to the camera-ready version of our paper. All compared methods were re-evaluated on shared, newly sampled sequences to support comprehensive statistical reporting and consistent comparisons.
