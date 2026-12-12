"""The fixed four-dendrite morphology used in Figures 1–5.

Lengths/diameters: µm; Ra: ohm cm; cm: µF/cm²; conductances: S/cm².
Only gap length and cell count vary. Stimulation and synapses belong to the
individual experiments.
"""
import _support  # Configure headless NEURON before importing it.
from neuron import h

DT = 0.02
h.load_file("stdrun.hoc")


def active_section(name, length, diameter, segments, sodium, potassium):
    section = h.Section(name=name)
    section.L, section.diam, section.nseg = length, diameter, segments
    section.Ra, section.cm = 100, 1
    section.insert("hh")
    section.gnabar_hh, section.gkbar_hh = sodium, potassium
    section.gl_hh, section.el_hh = 1 / 15000, -70
    return section


class Cells:
    def __init__(self, gap, count=1):
        self.somas, self.dendrites, self.somaAISs = [], [], []
        self.AISs, self.AISmyelins = [], []
        self.myelins, self.NORs, self.axonterminals = [], [], []
        for i in range(count):
            soma = active_section(f"soma{i}", 20, 20, 11, .01, .01)
            dendrites = []
            for j in range(4):
                dendrite = active_section(f"dend{i}_{j}", 300, 2.5, 101, .01, .01)
                for k, segment in enumerate(dendrite):
                    segment.diam = 2.5 - .02 * k
                    segment.gnabar_hh = segment.gkbar_hh = .01 - .00008 * k
                dendrite.connect(soma(.5))
                dendrites.append(dendrite)

            proximal = active_section(f"gap{i}", gap + 1e-8, 1.5, int(gap + 1), .01, .01)
            ais = active_section(f"AIS{i}", 30, 1.5, 30, 1, .2)
            length = 70 - gap + 1e-8
            distal = active_section(f"distal{i}", length, 1.5, int(length + 1), .01, .01)
            proximal.connect(soma(1))
            ais.connect(proximal(1))
            distal.connect(ais(1))

            myelins, nodes = [], []
            for j in range(20):
                myelin = h.Section(name=f"myelin{i}_{j}")
                myelin.L, myelin.diam, myelin.nseg = 100, 1, 101
                myelin.cm, myelin.Ra = .1, 100
                myelin.insert("pas")
                myelin.e_pas, myelin.g_pas = -70, 1 / 150000
                myelin.connect(distal(1) if j == 0 else nodes[j - 1](1))
                node = active_section(f"node{i}_{j}", 1, 1.5, 3, .2667, .0667)
                if j < 19:
                    node.connect(myelin(1))
                myelins.append(myelin)
                nodes.append(node)
            terminal = active_section(f"terminal{i}", 1, 1, 10, .01, .01)
            terminal.connect(nodes[18](1))

            self.somas.append(soma)
            self.dendrites.append(dendrites)
            self.somaAISs.append(proximal)
            self.AISs.append(ais)
            self.AISmyelins.append(distal)
            self.myelins.append(myelins)
            self.NORs.append(nodes)
            self.axonterminals.append(terminal)

        self.rec_t = h.Vector().record(h._ref_t)
        self.rec_v_somas = [h.Vector().record(s(.5)._ref_v) for s in self.somas]
        self.rec_v_AISs = [h.Vector().record(s(.5)._ref_v) for s in self.AISs]
        self.rec_v_axonterminals = [h.Vector().record(s(.5)._ref_v) for s in self.axonterminals]


def initialize(voltage=-70):
    h.CVode().active(0)
    h.celsius = 6.3
    h.dt = DT
    h.steps_per_ms = 1 / DT
    h.finitialize(voltage)


def clamp(section, amplitude, delay):
    stimulus = h.IClamp(section(.5))
    stimulus.amp, stimulus.delay, stimulus.dur = amplitude, delay, 1e9
    return stimulus
