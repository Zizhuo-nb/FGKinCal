# FGKinCal

**Continuous-time extrinsic calibration for dual laser profile scanners**

When a field robot crosses uneven ground, its frame can flex. The two scanners may then reconstruct the same leaf or stem at slightly different positions. FGKinCal estimates how each scanner’s position and orientation change relative to the robot body during a scan.

Given a robot trajectory and an initial static calibration, FGKinCal jointly estimates six-degree-of-freedom corrections for both scanners. It optimizes the coefficients of piecewise cubic functions directly in a GTSAM factor graph. The supplied robot trajectory stays fixed.

[Quick start](#quick-start) · [Method](#method) · [Results](#results) · [References](#references)

## Robot and scanner geometry

![The field robot viewed through the scanner frame and from outside](assets/platform.png)

*The two profile scanners face inward across the crop row. The photographs show the scanner frame (left) and the complete platform (right). Source: master’s thesis, Fig. 4.2.*

[Esser et al. (2023)](https://doi.org/10.1109/MRA.2023.3321402) describe the robot and its sensing system. [Esser et al. (2024)](https://doi.org/10.1109/ICRA57147.2024.10610208) describe the static system calibration that establishes the initial scanner poses.

| Front view | Oblique view |
| :---: | :---: |
| ![Front view showing changes in the angle between the two scan planes](assets/front.gif) | ![Oblique view showing the wheels following different terrain profiles](assets/oblique.gif) |

*These animations illustrate how uneven wheel tracks can flex the frame and change the scanner poses. The motion is schematic. It does not represent measured deformation.*

## Quick start

### 1. Install the dependencies

Use Python 3.11 in a virtual environment. The thesis experiments used Python 3.11.15 and GTSAM 4.2.2 on Ubuntu. The commands below use the Windows Python launcher and PowerShell.

```powershell
git clone https://github.com/Zizhuo-nb/FGKinCal.git
cd FGKinCal
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you already downloaded the source, open PowerShell in the folder containing `factor_graph_main.py` and start with the virtual environment command.

### 2. Prepare the input data

The example uses plot **P151** recorded on **21 August 2023** (`230821`). Place the data directory beside the repository, or change the data path in the next step.

```text
working_space/
├── FGKinCal/
│   ├── factor_graph_main.py
│   ├── requirements.txt
│   ├── config/
│   │   └── kin_calibration_config.json
│   ├── factor_graph/
│   └── src/
└── KinScanCal_data/
    └── P151/
        └── 230821/
            ├── 01_laserprofiles/
            │   ├── LP_LMI_P151_230821_l.bin
            │   └── LP_LMI_P151_230821_r.bin
            ├── 02_trajectory/
            │   └── TR_P151_230821_r.trj
            |   └── TR_P151_230821_l.trj
            └── 03_calibration/
                ├── system_config_lmi_l.xml
                └── system_config_lmi_r.xml
```

You need the original left and right laser profiles, the corresponding trajectory and the two scanner calibration files. A reconstructed point cloud alone does not provide these inputs. The XML files describe the initial sensor calibration. The [JSON configuration](config/kin_calibration_config.json) controls the optimization.

### 3. Run the calibration

From the repository root, run the following PowerShell block. If the data are stored elsewhere, set `$data` to the directory **containing** the plot folders.

```powershell
$data = "../KinScanCal_data"
$plot = "P151"
$date = "230821"

.\.venv\Scripts\python.exe .\factor_graph_main.py `
  --parent_dir "$data/" `
  --output_dir "./output/" `
  --calibration_dir "$data/$plot/$date/03_calibration" `
  --configfile "./config/kin_calibration_config.json" `
  --plot_id $plot `
  --date $date
```

Check that the terminal reports the expected trajectory and both profile files before optimization begins. The example writes results to `./output/`. For a different recording, change `$plot` and `$date` together and choose a separate output directory if you want to keep earlier results.

## Method

1. **Reconstruct the initial point clouds.** Transform the timestamped profiles into a common frame using the supplied trajectory and static scanner extrinsics.
2. **Find correspondences.** Separate ground and vegetation with the Cloth Simulation Filter (CSF). Downsample the two classes at different voxel sizes to retain fine plant geometry while reducing the number of ground points.
3. **Estimate continuous corrections.** Divide the trajectory into windows by distance traveled. Within each window, model the three rotational and three translational corrections for each scanner as cubic functions of time.
4. **Update the matches.** Solve the factor graph with Levenberg–Marquardt, apply the updated corrections and recompute correspondences for the next outer iteration.

The graph combines three types of factors.

| Factor | Role |
| --- | --- |
| Symmetric point-to-plane ICP | Aligns overlapping observations using surface normals from both point clouds. |
| Continuity | Penalizes differences in correction values and their first and second derivatives at adjacent window boundaries (C⁰, C¹, C²). |
| Boundary | Constrains the corrections at the ends of the trajectory. |

Joint optimization lets observations on either side of a window boundary influence the fitted curves. The estimated corrections can then be evaluated at individual profile timestamps.

[Glira et al. (2016)](https://doi.org/10.14358/PERS.82.12.945) used natural cubic splines to model time-dependent trajectory errors in UAV laser scanning. FGKinCal applies a related idea to a different quantity. It holds the body trajectory fixed and estimates the changing scanner-to-body transformations.

## Results

![Two sets of plant cross sections comparing static calibration, KinScanCal and FGKinCal](assets/comparison.png)

*Read each group of three columns from left to right — static calibration, KinScanCal, FGKinCal. Green points come from the left scanner and orange points from the right. The gap between the two colors is particularly visible along the curved leaves in the right-hand group. Source: master’s thesis, Fig. 5.9.*

The University of Bonn master’s thesis evaluated FGKinCal on **21 FieldPheno4D recordings** covering seven plots, with three acquisitions per plot. For each recording, the evaluation measured the standard deviation of M3C2 distances between the left and right reconstructions. The table gives the equally weighted mean of those standard deviations in millimeters. **Lower values indicate closer agreement.**

| Point clouds | Static calibration | KinScanCal | FGKinCal | Reduction vs. static |
| --- | ---: | ---: | ---: | ---: |
| All points | 11.069 | 7.016 | **6.856** | 38.06% |
| Plant points only | 16.137 | 10.601 | **10.487** | 35.01% |

FGKinCal achieved a lower standard deviation than KinScanCal in 12 of 21 recordings for all points and 17 of 21 for plant points. The mean advantage over KinScanCal was small, and the better method varied by recording.

The ICP RMSE printed during optimization measures the fit of the current correspondences. The table uses a separate M3C2 evaluation in CloudCompare. Neither metric establishes absolute accuracy against an independently measured scanner pose. Errors in the supplied trajectory can also affect the estimated corrections.

## Research background

FGKinCal was developed as part of a 2026 master’s thesis at the Institute of Geodesy and Geoinformation, University of Bonn. Chapter 4 describes the method, Chapter 5 reports the experiments, and Appendix A gives the per-recording results.

- **Dataset** — Felix Esser, Lasse Klingbeil and Heiner Kuhlmann. *FieldPheno4D* (2026).
- **Baseline** — Felix Esser, Phillip Umbach and Emili Sorsa. *KinScanCal: Kinematic Scanner Mounting Calibration for High-Consistent 3D Plant Reconstruction* (2025).

## References

1. **Robot platform** — Felix Esser, Radu Alexandru Rosu, André Cornelißen, Lasse Klingbeil, Heiner Kuhlmann and Sven Behnke (2023). [Field Robot for High-Throughput and High-Resolution 3D Plant Phenotyping: Towards Efficient and Sustainable Crop Production](https://doi.org/10.1109/MRA.2023.3321402). *IEEE Robotics & Automation Magazine*, 30(4), 20–29.
2. **Static calibration** — Felix Esser, Gereon Tombrink, André Cornelißen, Lasse Klingbeil and Heiner Kuhlmann (2024). [System Calibration of a Field Phenotyping Robot with Multiple High-Precision Profile Laser Scanners](https://doi.org/10.1109/ICRA57147.2024.10610208). *IEEE International Conference on Robotics and Automation (ICRA)*, 8471–8477.
3. **Spline trajectory correction** — Philipp Glira, Norbert Pfeifer and Gottfried Mandlburger (2016). [Rigorous Strip Adjustment of UAV-based Laserscanning Data Including Time-Dependent Correction of Trajectory Errors](https://doi.org/10.14358/PERS.82.12.945). *Photogrammetric Engineering & Remote Sensing*, 82(12), 945–954.

## Acknowledgements

This project builds upon KinScanCal, originally developed by
Felix Esser, Phillip Umbach, and Emili Sorsa.

The continuous-time factor graph-based extrinsic calibration
framework was developed by Zizhuo Zhang as part of his
master's thesis at the University of Bonn.



## License

See [LICENSE](LICENSE) for the software license.

