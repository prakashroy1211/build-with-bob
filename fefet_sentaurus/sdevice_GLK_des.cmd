* =====================================================================
*  Sentaurus Device: planar Si:HfO2 FeFET (MFIS), GLK model
*  Ginzburg-Landau-Khalatnikov: LK + gradient energy g (domain-wall
*  coupling between neighbouring FE nodes) -> multi-domain switching.
* ---------------------------------------------------------------------
*  1) sde -e -l sde_fefet_dvs.cmd     ->  fefet_msh.tdr
*     For grain-to-grain Ec spread: set Ngrain (e.g. 10) in the sde file,
*     then append the blocks printed by
*        python3 lk_params.py --grains 10 --sigma 0.15
*     to SiHfO2_GLK.par.
*  2) sdevice sdevice_GLK_des.cmd     ->  IdVg_fefet_GLK_des.plt
*                                         GLK_snap*_des.tdr (domains)
*  Lines marked [VERIFY] depend on the release: README section 5.
* =====================================================================

File {
  Grid      = "fefet_msh.tdr"
  Parameter = "SiHfO2_GLK.par"
  Current   = "fefet_GLK"
  Plot      = "fefet_GLK"
  Output    = "fefet_GLK"
}

Electrode {
  { Name = "source"    Voltage = 0.0 }
  { Name = "drain"     Voltage = 0.0 }
  { Name = "substrate" Voltage = 0.0 }
  * TiN gate. Triangular waveform (volts at seconds), 0.2 V/us:
  *   0 -> +5 V (pre-poling) -> -5 V (erase) -> +5 V (program) -> -5 V
  { Name = "gate" WorkFunction = 4.6
    Voltage = (0 at 0, 5 at 25e-6, -5 at 75e-6, 5 at 125e-6, -5 at 175e-6) }
}

Physics {
  EffectiveIntrinsicDensity( OldSlotboom )
  Mobility( DopingDependence HighFieldSaturation Enormal )
  Recombination( SRH( DopingDependence ) )
}

* Ferroelectric Si:HfO2 (all FE_i regions). The GLK gradient term comes
* from g1, g6 > 0 in SiHfO2_GLK.par; the model keyword is the same as LK.
* [VERIFY] model selection for your release (README section 5).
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

  * ---- 3) transient gate sweep; snapshots every 25 us show the
  *      domain pattern (Polarization/Vector) during switching -------
  NewCurrentPrefix = "IdVg_"
  Transient (
    InitialTime = 0  FinalTime = 175e-6
    InitialStep = 1e-9  MinStep = 1e-15  MaxStep = 0.25e-6
    Increment = 1.5  Decrement = 2
  ){ Coupled { Poisson Electron Hole FEPolarization }
     Plot ( FilePrefix = "GLK_snap"
            Time = (25e-6; 50e-6; 75e-6; 100e-6; 125e-6; 150e-6; 175e-6) NoOverwrite )
  }
}
