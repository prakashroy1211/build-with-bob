# Si:HfO2 FeFET in Sentaurus Device: LK and GLK models

Sentaurus decks and Si-doped HfO2 material parameters for a planar n-channel
FeFET (TiN / 10 nm Si:HfO2 / 1 nm SiO2 / p-Si), with the ferroelectric modelled by
the Landau-Khalatnikov (LK) or the Ginzburg-Landau-Khalatnikov (GLK) equation.

| File | What it is |
|---|---|
| `sde_fefet_dvs.cmd` | Structure + doping + mesh (Sentaurus Structure Editor) |
| `sdevice_LK_des.cmd` | Device deck, LK model (g = 0) |
| `sdevice_GLK_des.cmd` | Device deck, GLK model (g > 0, multi-domain) |
| `SiHfO2_LK.par` / `SiHfO2_GLK.par` | Si:HfO2 parameters in Sentaurus units |
| `lk_params.py` | Checker / converter: Pr, Ec, tau, unit conversion, fit to your Pr/Ec, P-E loop, grain blocks |

## 1. Si:HfO2 property values

Equations (Landau-Devonshire convention, the one the values below belong to):

```
LK :  rho dP/dt = E - (2 alpha P + 4 beta P^3 + 6 gamma P^5)
GLK:  rho dP/dt = E - (2 alpha P + 4 beta P^3 + 6 gamma P^5) + g lap(P)
      free energy f = alpha P^2 + beta P^4 + gamma P^6 + (g/2)|grad P|^2 - E.P
```

### Recommended set: calibrated on a 10 nm Si:HfO2 capacitor

| Quantity | Symbol | SI value | Sentaurus `.par` (cm units) | Source |
|---|---|---|---|---|
| Landau coeff., polar axis (y) | alpha | -5.37e8 m/F | `alpha2 = -5.37e10` cm/F | Lizzit & Esseni 2021 [1] |
| Landau coeff. | beta | 9.62e8 m^5/(F C^2) | `beta2 = 9.62e18` cm^5/(F C^2) | [1] |
| Landau coeff. | gamma | 9.59e10 m^9/(F C^4) | `gamma2 = 9.59e28` cm^9/(F C^4) | [1] |
| Viscosity (switching damping) | rho | 30 Ohm m | `rho = 3.0e3` Ohm cm | [1] |
| Non-polar axis (x) | alpha_x | +1.3e10 m/F | `alpha1 = 1.3e12` cm/F, `beta1 = gamma1 = 0` | value used in a Sentaurus HZO deck [2] |
| Gradient / domain coupling | g | 1e-10 m^3/F | GLK: `g1 = g6 = 1e-4` cm^3/F, `g2 = 0`; LK: all 0 | range used in Sentaurus NC-FET work [5] |
| Background permittivity | eps_b | 10 | `epsilon = 10` | chosen here, see note |

What this set gives (computed by `python3 lk_params.py`):

| Check | Value |
|---|---|
| Remanent polarization Pr | 20.0 uC/cm^2 |
| Coercive field Ec (quasi-static) | 1.10 MV/cm (1.11 MV/cm in a 1 kHz loop) |
| P at 3 MV/cm (saturation) | 24.5 uC/cm^2 |
| Switching time constant tau = rho/(2 abs(alpha)) | 27.9 ns (paper: about 28 ns) |
| LK susceptibility at Pr / at 3 MV/cm | 28.3 / 11.3 |

Note on `epsilon`: in the LK model the Landau term already gives part of the
dielectric response (+28 at remanence). The total small-signal permittivity is
`eps_b + chi_LK`. With `eps_b = 10` it is about 21 to 38, which brackets the
measured value of about 30 for ferroelectric Si:HfO2. A published Sentaurus HZO deck used 33 [2]. If
you do the same, the simulated capacitance comes out higher than measured.

Equivalent values for the analytic Preisach model, which is also in the `.par` files in
case your release runs it: `P_r = 2.0e-5` C/cm^2, `P_s = 2.45e-5` C/cm^2,
`F_c = 1.1e6` V/cm. All are set along y only; `P_s = 0` switches x and z off [6].

Rest of the stack in the decks: 1 nm SiO2 IL (eps 3.9), TiN work function 4.6 eV,
p-Si 3e17 cm^-3, n+ S/D 1e20 cm^-3, Lg = 100 nm.

### Using your own measured Pr and Ec

With gamma = 0 in the same convention:

```
alpha = -3*sqrt(3)*Ec / (4*Pr)        beta = 3*sqrt(3)*Ec / (8*Pr^3)
```

Example for Pr = 20 uC/cm^2 and Ec = 1.1 MV/cm: alpha = -7.14e8 m/F (-7.14e10 cm/F) and
beta = 8.93e9 m^5/(F C^2) (8.93e19 cm^5/(F C^2)). The script does this, converts the
units and can keep a gamma you choose:

```
python3 lk_params.py --pr 20 --ec 1.1                  # gamma = 0
python3 lk_params.py --pr 18 --ec 1.0 --gamma 9.59e10  # keep a gamma (SI)
python3 lk_params.py --loop loop.csv                   # P-E and D-E loop to overlay on your data
```

## 2. LK vs GLK in Sentaurus

Both decks solve the same equation. The only difference is the gradient coefficient g.

* **LK (`SiHfO2_LK.par`, g = 0):** each FE mesh node follows its own LK equation
  with its local field. There is no coupling between neighbours.
* **GLK (`SiHfO2_GLK.par`, g > 0):** the gradient energy couples neighbouring nodes,
  so domains and domain walls form. A very large g forces uniform P, which is the
  single-domain LK of compact models.
* **Mesh:** the wall width is `xi = sqrt(g/(2 abs(alpha)))`. That is 0.31 nm for
  g = 1e-4 cm^3/F. The 1 nm FE mesh (`dxFE` in the sde file) does not resolve walls this
  thin. Either refine the mesh, or use g = 1e-3 cm^3/F (xi = 1 nm) and check that
  results do not change across g = 1e-4 to 1e-3 cm^3/F.
* **Grain-to-grain spread:** Lizzit & Esseni model the polycrystalline film with a
  normally distributed Ec [1]. Here, set `Ngrain` > 1 in `sde_fefet_dvs.cmd`. Then append
  the output of `python3 lk_params.py --grains <Ngrain> --sigma 0.15` to
  `SiHfO2_GLK.par`. Each grain gets alpha, beta and gamma multiplied by the same random
  factor s, which keeps Pr and scales Ec by s.

## 3. How to run

```
sde -e -l sde_fefet_dvs.cmd        # -> fefet_msh.tdr
sdevice sdevice_LK_des.cmd         # -> IdVg_fefet_LK_des.plt, LK_snap*_des.tdr
sdevice sdevice_GLK_des.cmd        # -> IdVg_fefet_GLK_des.plt, GLK_snap*_des.tdr
```

* **Gate waveform:** a transient triangle, 0 -> +5 -> -5 -> +5 -> -5 V at
  0.2 V/us, with Vd = 50 mV. This rate is slow compared with tau = 28 ns, so the loops are
  close to quasi-static.
* **Why transient:** the rho dP/dt term keeps Newton stable through switching, where
  a quasistationary ramp tends to fail at the fold of the S-curve.
* **Plots:** use drain `TotalCurrent` against gate `OuterVoltage` for the Id-Vg loop.
  The gate `Charge` against voltage is the stack P-V. Use `Polarization/Vector` in the
  snapshots for domain patterns.

## 4. What to expect: memory window vs negative capacitance

For a single domain, the 10 nm Si:HfO2 / 1 nm SiO2 stack is capacitance matched:

```
C_IL = 3.45 uF/cm^2  <  min |C_FE| = 8.43 uF/cm^2
```

Because C_MOS is never larger than C_IL, the negative-capacitance branch is stable
everywhere. A pure LK simulation of this stack therefore gives a steep, nearly
hysteresis-free Id-Vg (NC-FET behaviour), **not** a memory window. This is not a
deck error. Lizzit & Esseni likewise found that charge trapping in the
ferroelectric/dielectric stack is needed to reproduce the measured hysteresis [1].
To get a memory window, do one of the following:

1. Add trapping at the FE/IL interface, as in [1]. This is the physical route.
2. Use GLK with `Ngrain` > 1 and an Ec spread, so domains switch at different fields.
3. Use a thicker FE. A single domain needs tFE > 24 nm for this set; check with
   `lk_params.py --tfe ...`. An MFMIS stack with a smaller FE area also works.
4. Use the Preisach model with the `P_r`/`P_s`/`F_c` above. It is always hysteretic.

Fully reversing 20 uC/cm^2 through 1 nm SiO2 without traps also needs about
5.8 V across the IL alone, far above SiO2 breakdown. Real devices rely on
trapping for this.

## 5. Check these keywords against your Sentaurus release

The Synopsys manual is not public, so the syntax below comes from secondary sources.

| Item | Status |
|---|---|
| `Physics { Polarization }` turns on the ferroelectric model. Recent releases have analytic Preisach, a directional GLK model (the default) and a Solver II edge-based GLK model [3] | confirmed |
| `Plot { Polarization/Vector }` | confirmed [3] |
| `FEPolarization` solved in `Coupled { Poisson Electron Hole ... }` | confirmed by users, release 2017.09 [4] |
| Preisach set `P_r`, `P_s`, `F_c`, `tau_E`, `tau_P`, `kappa`; `P_s = 0` disables a direction | confirmed in an older user guide [6] |
| GLK names `alpha1`, `alpha2`, `beta1`, `beta2`, `g1`, `g2`, `g6`, `rho` | from a published Sentaurus parameter table [2] |
| `gamma1`/`gamma2` names; all GLK parameters inside the `Polarization` set | **inferred, not verified** |
| Free-energy convention (`alpha P^2` vs `alpha/2 P^2`) | **check the manual.** If it is `alpha/2 P^2`, run `lk_params.py --half-convention` |

Three checks, a few minutes in total:

1. **Default parameters:** run `sdevice -P:HfO2` in an empty folder. It writes the
   default HfO2 parameter file. Find the set that holds alpha/beta/gamma, then copy
   its exact block and parameter names into `SiHfO2_*.par`.
2. **Manual:** open the "Ferroelectric Materials" chapter of the Sentaurus Device
   User Guide (in your installation under `$STROOT/tcad/$STRELEASE`, or on
   SolvNetPlus). Confirm the model selection, the equation name and the convention.
3. **Log file:** after a run, `fefet_LK_des.log` lists the models and parameter
   values that sdevice actually used. An unknown keyword stops the run with a
   parse error that names it.

## Sources

The full texts could not be fetched from the environment these files were written
in. Values were taken from quoted excerpts and cross-checked numerically with
`lk_params.py`. Verify the table against the papers before publishing.

1. D. Lizzit and D. Esseni, "Operation and Design of Ferroelectric FETs for a BEOL
   Compatible Device Implementation", ESSDERC 2021.
   <https://arxiv.org/abs/2209.05133> (Sentaurus GLK; Si:HfO2 alpha, beta, gamma, rho; trapping)
2. Wen, Halter, Begon-Lours, Luisier, "Physical modeling of HZO-based ferroelectric
   field-effect transistors with a WOx channel", Front. Nanotechnol. 4:900592 (2022).
   <https://www.frontiersin.org/journals/nanotechnology/articles/10.3389/fnano.2022.900592/full>
   (S-Device parameter names, alpha1 = 1.3e12 cm/F, eps 33, rho 2.25e4 Ohm cm for HZO)
3. Sentaurus Device training mirror, ferroelectrics:
   <https://ghzphy.github.io/Sentaurus_Training/sd/sd_18.html>
4. ResearchGate threads using `FEPolarization`:
   <https://www.researchgate.net/post/Negative_Capacitance_FET_in_Sentaurus_TCAD_How_to_make_simulations_converge>,
   <https://www.researchgate.net/post/TCAD_Sentaurus_Workbench-making_an_SDevice_simulation_converge>
5. UC Berkeley EECS-2022-34, NC-FET design with the Sentaurus GLK model
   (g = 8e-5 cm^3/F): <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-34.pdf>
6. Sentaurus Device User Guide (older release, Preisach parameters):
   <https://www.scribd.com/doc/80789382/sdevice-ug>
