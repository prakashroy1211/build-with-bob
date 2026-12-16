;; =====================================================================
;;  Sentaurus Structure Editor: planar n-channel Si:HfO2 FeFET (MFIS)
;;      TiN gate / 10 nm Si:HfO2 (FE) / 1 nm SiO2 (IL) / p-Si
;;  Run:    sde -e -l sde_fefet_dvs.cmd        ->  fefet_msh.tdr
;;  Units:  um.  y = 0 at the Si surface, y > 0 into the substrate, so
;;          the gate stack is at y < 0.  Polar axis of the FE = y.
;;  FE region(s): material "HfO2", named FE_1 ... FE_<Ngrain>.
;; =====================================================================
(sde:clear)
(sdegeo:set-default-boolean "ABA")

;; ---------------- geometry [um] ----------------
(define Lg     0.100)    ; gate length
(define Lsp    0.020)    ; spacer length
(define Lsd    0.080)    ; source / drain length (contact on top)
(define tIL    0.001)    ; SiO2 interfacial layer
(define tFE    0.010)    ; Si:HfO2 ferroelectric
(define Hsub   0.300)    ; substrate depth
(define Ngrain 1)        ; FE grains along x: 1 = one FE region (LK, GLK)
                         ; >1 = FE_1..FE_N for a grain-to-grain Ec spread
;; ---------------- doping [cm^-3] ----------------
(define NA     3e17)     ; p-substrate, boron
(define NSD    1e20)     ; n+ source / drain peak, arsenic
(define Xj     0.030)    ; S/D junction depth [um]
;; ---------------- mesh [um] ----------------
(define dxFE   0.001)    ; spacing along x in the gate stack (GLK: <= ~1 nm)

;; derived coordinates
(define xg   (/ Lg 2.0))
(define xsp  (+ xg Lsp))
(define xmax (+ xsp Lsd))
(define yIL  (- tIL))
(define yFE  (- (+ tIL tFE)))
(define wg   (/ Lg Ngrain))

;; ---------------- regions ----------------
(sdegeo:create-rectangle (position (- xmax) 0 0) (position xmax Hsub 0) "Silicon" "substrate")
(sdegeo:create-rectangle (position (- xg) yIL 0) (position xg 0 0) "SiO2" "IL")
(do ((i 0 (+ i 1))) ((= i Ngrain))
  (sdegeo:create-rectangle
    (position (+ (- xg) (* i wg)) yFE 0)
    (position (+ (- xg) (* (+ i 1) wg)) yIL 0)
    "HfO2" (string-append "FE_" (number->string (+ i 1)))))
(sdegeo:create-rectangle (position (- xsp) yFE 0) (position (- xg) 0 0) "Si3N4" "spacer_L")
(sdegeo:create-rectangle (position xg yFE 0) (position xsp 0 0) "Si3N4" "spacer_R")

;; ---------------- contacts ----------------
(sdegeo:define-contact-set "gate"      4 (color:rgb 1 0 0) "##")
(sdegeo:define-contact-set "source"    4 (color:rgb 0 1 0) "##")
(sdegeo:define-contact-set "drain"     4 (color:rgb 0 0 1) "##")
(sdegeo:define-contact-set "substrate" 4 (color:rgb 1 0 1) "##")
;; gate = top edge of every FE grain
(do ((i 0 (+ i 1))) ((= i Ngrain))
  (sdegeo:define-2d-contact
    (find-edge-id (position (+ (- xg) (* (+ i 0.5) wg)) yFE 0)) "gate"))
(sdegeo:define-2d-contact (find-edge-id (position (- (+ xsp (/ Lsd 2.0))) 0 0)) "source")
(sdegeo:define-2d-contact (find-edge-id (position (+ xsp (/ Lsd 2.0)) 0 0)) "drain")
(sdegeo:define-2d-contact (find-edge-id (position 0 Hsub 0)) "substrate")

;; ---------------- doping ----------------
(sdedr:define-constant-profile "Prof.Sub" "BoronActiveConcentration" NA)
(sdedr:define-constant-profile-region "Place.Sub" "Prof.Sub" "substrate")
;; n+ S/D: Gaussian from the surface; the baselines stop 10 nm outside
;; the gate edge, so the lateral tail puts the junction ~2 nm under it
(sdedr:define-refeval-window "BL.Source" "Line" (position (- xmax) 0 0) (position (- (+ xg 0.010)) 0 0))
(sdedr:define-refeval-window "BL.Drain"  "Line" (position (+ xg 0.010) 0 0) (position xmax 0 0))
(sdedr:define-gaussian-profile "Prof.SD" "ArsenicActiveConcentration"
  "PeakPos" 0 "PeakVal" NSD "ValueAtDepth" NA "Depth" Xj "Gauss" "Factor" 0.5)
(sdedr:define-analytical-profile-placement "Place.Source" "Prof.SD" "BL.Source" "Both" "NoReplace" "Eval")
(sdedr:define-analytical-profile-placement "Place.Drain"  "Prof.SD" "BL.Drain"  "Both" "NoReplace" "Eval")

;; ---------------- mesh ----------------
;; whole device
(sdedr:define-refeval-window "RW.All" "Rectangle" (position (- xmax) yFE 0) (position xmax Hsub 0))
(sdedr:define-refinement-size "RS.All" 0.020 0.020 0.002 0.002)
(sdedr:define-refinement-function "RS.All" "DopingConcentration" "MaxTransDiff" 1)
(sdedr:define-refinement-placement "RP.All" "RS.All" "RW.All")
;; channel and junctions
(sdedr:define-refeval-window "RW.Ch" "Rectangle" (position (- xsp) 0 0) (position xsp 0.030 0))
(sdedr:define-refinement-size "RS.Ch" 0.002 0.002 0.0005 0.0002)
(sdedr:define-refinement-function "RS.Ch" "MaxLenInt" "Silicon" "SiO2" 0.0002 1.3)
(sdedr:define-refinement-placement "RP.Ch" "RS.Ch" "RW.Ch")
;; gate stack (FE + IL): fine along x so GLK domain walls can form
(sdedr:define-refeval-window "RW.Stack" "Rectangle" (position (- xg) yFE 0) (position xg 0 0))
(sdedr:define-refinement-size "RS.Stack" dxFE 0.001 (/ dxFE 2.0) 0.0005)
(sdedr:define-refinement-placement "RP.Stack" "RS.Stack" "RW.Stack")

(sde:build-mesh "snmesh" "" "fefet")
