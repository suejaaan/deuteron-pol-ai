"""Series-tank Q-meter circuit with four transmission lines, for fitting both pyNMR outputs (phase and diode).

Adapted from QMeterSim (J. Maxwell, MIT licence, github.com/jdmax/QMeterSim, web/qmeter.py), which builds on the
Houlden & Court MathCAD model (Court et al., NIM A 527 (2004) 253). The circuit is the JLab Q-meter of
Maxwell et al., NIM A 1087 (2026) 171417: varactor-tuned series tank, constant-current resistor, mixer (phase
output) and diode rectifier (diode output) after one RF gain stage, and an electronic reference phase shifter.

The four lines cover both tank topologies:
    warm tank + resonant cable:  n_coil ~ k (k lambda/2 between capacitor and coil), n_sup = n_sig ~ 0
    cold tank (C at the coil):   n_coil ~ 0, supply and signal lines long (n_sup, n_sig > 0)
The reference line is not modelled as a cable: its delay and the phase shifter's frequency dependence enter
the output as phi(f) = phi0 + 360 * (f - F_REF) * tau  (degrees; tau in us, f in MHz).

The sample enters through the coil inductance, L = L0 (1 + 4 pi eta_fill chi), chi = chi' - i chi'' (passed in
as `chi`). No false-asymmetry term (xi): chi' goes through the circuit instead.

Changes from QMeterSim: cable lengths are fit parameters in units of lambda/2 at F_REF (not tied to the Larmor
frequency); the tank capacitance is in pF; outputs carry gain and offset; the diode output may have a
quadratic term (rectifier non-linearity).
"""
import numpy as np

F_REF = 31.75  # MHz; reference frequency for cable lengths and the phase slope

# fixed circuit constants (QMeterSim defaults; the JLab Q-meter)
R_CC = 681.0        # constant-current resistor, ohm
R_AMP = 50.0        # mixer / amplifier input, ohm
R_SOURCE = 50.0     # RF source impedance, ohm
V_F = 0.78          # cable velocity factor (only sets metres per lambda/2)
L_CAB = 2.54e-7     # cable inductance per metre, H/m
C_CAB = 95.2e-12    # cable capacitance per metre, F/m
LAMBDA2_M = V_F * 2.998e8 / (2 * F_REF * 1e6)   # lambda/2 at F_REF, metres (~3.68 m)

# fitted parameters: name, unit, default, lower, upper
HARDWARE = [
    ('L0', 'nH', 200.0, 10.0, 2000.0),        # coil inductance
    ('r_coil', 'ohm', 0.5, 0.01, 20.0),       # coil series resistance
    ('c_stray', 'pF', 1.0, 0.0, 50.0),        # capacitance across the coil
    ('r_damp', 'ohm', 2.0, 0.0, 100.0),       # damping resistor in the tank leg
    ('alpha', '1/m', 0.0343, 0.001, 0.5),     # cable attenuation
    ('n_coil', 'lambda/2', 0.0, 0.0, 4.0),    # capacitor -> coil cable
    ('n_sup', 'lambda/2', 0.0, 0.0, 4.0),     # source -> tank supply cable
    ('n_sig', 'lambda/2', 0.0, 0.0, 4.0),     # tank -> amplifier signal cable
]
TUNE = [
    ('C', 'pF', 100.0, 1.0, 5000.0),          # tank (varactor) capacitance
]
READOUT = [
    ('phi0', 'deg', 0.0, -540.0, 540.0),      # reference phase at F_REF
    ('tau', 'us', 0.0, -2.0, 2.0),            # reference delay relative to the signal path (phase slope)
    ('g_p', 'V', 1.0, 1e-4, 1e4),             # phase-output gain
    ('o_p', 'V', 0.0, -20.0, 20.0),           # phase-output offset
    ('g_d', 'V', 1.0, 1e-4, 1e4),             # diode-output gain
    ('g_d2', 'V', 0.0, -1e4, 1e4),            # diode quadratic term
    ('o_d', 'V', 0.0, -20.0, 20.0),           # diode-output offset
]
ALL = HARDWARE + TUNE + READOUT
NAMES = [p[0] for p in ALL]
HARDWARE_NAMES = [p[0] for p in HARDWARE]
DEFAULTS = {p[0]: p[2] for p in ALL}
BOUNDS = {p[0]: (p[3], p[4]) for p in ALL}


def tank_voltage(f_mhz, p, chi=0.0):
    """Complex RF voltage at the amplifier input, for a unit source. p: dict with HARDWARE and TUNE names."""
    w = 2 * np.pi * np.asarray(f_mhz, float) * 1e6
    vel = V_F * 2.998e8
    gam = p['alpha'] + 1j * w / vel
    z0 = np.sqrt((2 * 50 * p['alpha'] + 1j * w * L_CAB) / (1j * w * C_CAB))

    def trans(zs, n):          # impedance seen through a line of n lambda/2 terminated by zs
        if n <= 0:
            return zs * np.ones_like(w, dtype=complex)
        t = np.tanh(gam * n * LAMBDA2_M)
        return z0 * (zs + z0 * t) / (z0 + zs * t)

    def carry(v, zs, n):       # open-circuit voltage at the far end of a line driven by (v, zs)
        if n <= 0:
            return v
        x = gam * n * LAMBDA2_M
        return v / (np.cosh(x) + (zs / z0) * np.sinh(x))

    L = p['L0'] * 1e-9 * (1 + 4 * np.pi * p.get('eta_fill', 0.0) * chi) if np.any(chi) else p['L0'] * 1e-9
    zl_pure = p['r_coil'] + 1j * w * L
    zl = zl_pure / (1 + 1j * w * p['c_stray'] * 1e-12 * zl_pure)
    z_tank = p['r_damp'] + 1 / (1j * w * p['C'] * 1e-12) + trans(zl, p['n_coil'])

    z_sup = trans(R_SOURCE, p['n_sup'])
    v_sup = carry(1.0, R_SOURCE, p['n_sup']) * 50 / (50 + z_sup)
    z_cc = R_CC + 50 * z_sup / (50 + z_sup)
    v_eq = v_sup * z_tank / (z_tank + z_cc)
    z_eq = z_tank * z_cc / (z_tank + z_cc)
    z_tot = trans(z_eq, p['n_sig'])
    return carry(v_eq, z_eq, p['n_sig']) * R_AMP / (R_AMP + z_tot)


def outputs(f_mhz, p, chi=0.0):
    """(phase, diode) output voltages. p: dict with all NAMES (plus eta_fill if chi is given)."""
    f = np.asarray(f_mhz, float)
    v = tank_voltage(f, p, chi)
    phi = np.deg2rad(p['phi0'] + 360.0 * (f - F_REF) * p['tau'])
    phase = p['g_p'] * np.real(v * np.exp(-1j * phi)) + p['o_p']
    a = np.abs(v)
    diode = p['g_d'] * a + p['g_d2'] * a**2 + p['o_d']
    return phase, diode


def resonance_mhz(p):
    """Bare tank resonance 1 / (2 pi sqrt(L0 C)), MHz (ignores cables and stray C)."""
    return 1e-6 / (2 * np.pi * np.sqrt(p['L0'] * 1e-9 * p['C'] * 1e-12))


# ---------------------------------------------------------------------------------------------------------------
# Liverpool Q-meter exactly as in the RGC analysis (qmeter_dulya_fit/model.py, which follows the UVA group's
# data_creation/physics/baseline.py): ideal constant current, series leg R_small + C + (coil through a cable of
# electrical length `trim` at F_REF), amplifier input R1 in parallel. Its own constants, not the QMeterSim ones.
LIV_R, LIV_R1, LIV_R_SMALL = 619.0, 50.0, 10.0
LIV_BETA1, LIV_Z_CABLE, LIV_D_CAB, LIV_M_CAB = 4.752e-9, 50.0, 1.027e-10, 2.542e-7


def liverpool_voltage(f_mhz, p, chi=0.0):
    """Complex tank voltage per unit drive (I = 1/R). p: L0 nH, r_coil ohm, c_stray pF, alpha, C pF,
    trim (rad of cable phase at F_REF; pi = lambda/2). chi is the effective 4 pi eta chi."""
    w = 2 * np.pi * np.asarray(f_mhz, float) * 1e6
    w_ref = 2 * np.pi * F_REF * 1e6
    z0 = np.sqrt((2 * LIV_Z_CABLE * p['alpha'] + 1j * w * LIV_M_CAB) / (1j * w * LIV_D_CAB))
    gam = p['alpha'] + 1j * LIV_BETA1 * w
    zl = p['r_coil'] + 1j * w * p['L0'] * 1e-9 * (1 + chi)
    zl = zl / (1 + 1j * w * p['c_stray'] * 1e-12 * zl)
    t = np.tanh(gam * p['trim'] / (LIV_BETA1 * w_ref))
    zt = z0 * (zl + z0 * t) / (z0 + zl * t)
    zleg = LIV_R_SMALL + 1 / (1j * w * p['C'] * 1e-12) + zt
    return (LIV_R1 / (1 + LIV_R1 / zleg)) / LIV_R
