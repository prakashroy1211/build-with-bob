* =====================================================================
*  Sentaurus Device: planar Si:HfO2 FeFET (MFIS), LK model
*  Landau-Khalatnikov = GLK equation with g = 0: every FE mesh node
*  follows its own LK equation (no domain-wall coupling).
* ---------------------------------------------------------------------
*  1) sde -e -l sde_fefet_dvs.cmd     ->  fefet_msh.tdr
*  2) sdevice sdevice_LK_des.cmd      ->  IdVg_fefet_LK_des.plt (Id-Vg loop)
*                                         LK_snap*_des.tdr (P snapshots)
*  Lines marked [VERIFY] depend on the release: README section 5.
* =====================================================================

File {
  Grid      = "fefet_msh.tdr"
  Parameter = "SiHfO2_LK.par"
  Current   = "fefet_LK"
  Plot      = "fefet_LK"
  Output    = "fefet_LK"
}

Electrode {
  { Name = "source"    Voltage = 0.0 }
  { Name = "drain"     Voltage = 0.0 }
  { Name = "substrate" Voltage = 0.0 }
  * TiN gate. Triangular waveform (volts at seconds), 0.2 V/us:
  *   0 -> +5 V (pre-poling) -> -5 V (erase) -> +5 V (program) -> -5 V
  * Read the Id-Vg loop from the last two ramps (75 us ... 175 us).
  { Name = "gate" WorkFunction = 4.6
    Voltage = (0 at 0, 5 at 25e-6, -5 at 75e-6, 5 at 125e-6, -5 at 175e-6) }
}

Physics {
  EffectiveIntrinsicDensity( OldSlotboom )
  Mobility( DopingDependence HighFieldSaturation Enormal )
  Recombination( SRH( DopingDependence ) )
}

* Ferroelectric Si:HfO2: every FE_i region has material HfO2.
* [VERIFY] Recent releases: plain Polarization selects the directional
* Ginzburg-Landau-Khalatnikov model (the default). Older releases
* default to the Preisach model; use the GLK selector your manual lists.
Physics ( Material = "HfO2" ) {
  Polarization
}

Math {
  Extrapolate
  Derivatives
  RelErrControl
  Digits = 5
  ErrRef( Electron ) = 1e10
  ErrRef( Hole ) = 1e10
  Iterations = 20
  NotDamped = 50
  Method = Blocked
  SubMethod = Pardiso
  * backward Euler is the robust choice for the stiff LK equation
  Transient = BE
}

Plot {
  eDensity hDensity
  eCurrent/Vector hCurrent/Vector TotalCurrent/Vector
  ElectricField/Vector Potential SpaceCharge
  ConductionBandEnergy ValenceBandEnergy
  Doping DonorConcentration AcceptorConcentration
  Polarization/Vector
}

Solve {
  * ---- 1) equilibrium, gate at 0 V ----------------------------------
  Coupled ( Iterations = 100 LineSearchDamping = 1e-4 ) { Poisson }
  * [VERIFY] FEPolarization = ferroelectric polarization equation
  Coupled ( Iterations = 100 ) { Poisson Electron Hole FEPolarization }

  * ---- 2) read-out drain bias ---------------------------------------
  Quasistationary (
    InitialStep = 0.1  Increment = 1.5  MinStep = 1e-6  MaxStep = 0.5
    Goal { Name = "drain" Voltage = 0.05 }
  ){ Coupled { Poisson Electron Hole FEPolarization } }

  * ---- 3) transient gate sweep (waveform in the Electrode section) --
  * MaxStep 0.25 us = at most 50 mV of gate voltage per step.
  NewCurrentPrefix = "IdVg_"
  Transient (
    InitialTime = 0  FinalTime = 175e-6
    InitialStep = 1e-9  MinStep = 1e-15  MaxStep = 0.25e-6
    Increment = 1.5  Decrement = 2
  ){ Coupled { Poisson Electron Hole FEPolarization }
     Plot ( FilePrefix = "LK_snap" Time = (25e-6; 75e-6; 100e-6; 125e-6; 175e-6) NoOverwrite )
  }
}
