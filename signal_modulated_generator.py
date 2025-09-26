import numpy as np
from scipy.fft import fft, fftfreq, fftshift
import matplotlib.pyplot as plt

class Signal:
    signal_t = np.ndarray
    signal_f = [np.ndarray, np.ndarray]

def generate_am_modulation(signal, x, amplitud_portadora, frecuencia_portadora, frecuencia_muestreo):
    # Implementar modulación AM
    senal_modulada_am = (amplitud_portadora + signal) * np.cos(2 * np.pi * frecuencia_portadora * x)
    # Espectro de la señal modulada en AM
    xf = fftfreq(len(senal_modulada_am), 1/frecuencia_muestreo)
    yf = fft(senal_modulada_am)
    yf = np.abs(yf)/len(signal)
    final_signal = Signal()
    final_signal.signal_t = senal_modulada_am
    final_signal.signal_f = [xf, yf]
    return final_signal

def generate_fm_modulation(signal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_frecuencia, frecuencia_muestreo):

    # Implementar modulación FM
    senal_modulada_fm = amplitud_portadora * np.cos(2 * np.pi * frecuencia_portadora * x + 2 * np.pi * sensibilidad_frecuencia * np.cumsum(signal) / frecuencia_muestreo)

    # Espectro de la señal modulada en FM
    xf = fftshift(fftfreq(len(senal_modulada_fm), 1 / frecuencia_muestreo))
    yf = np.abs(fftshift(fft(senal_modulada_fm)))
    final_signal = Signal()
    final_signal.signal_t = senal_modulada_fm
    final_signal.signal_f = [xf, yf]
    return final_signal

def generate_pm_modulation(signal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_fase, frecuencia_muestreo):

    # Implementar modulación PM
    senal_modulada_pm = amplitud_portadora * np.cos(2 * np.pi * frecuencia_portadora * x + sensibilidad_fase * signal)

    # Espectro de la señal modulada en PM
    xf = fftshift(fftfreq(len(senal_modulada_pm), 1 / frecuencia_muestreo))
    yf = np.abs(fftshift(fft(senal_modulada_pm)))
    final_signal = Signal()
    final_signal.signal_t = senal_modulada_pm
    final_signal.signal_f = [xf, yf]
    return final_signal