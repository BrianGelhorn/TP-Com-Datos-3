import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp, square, sawtooth
from scipy.fft import fft, fftfreq
from scipy.io import wavfile
import signal_modulated_generator as smg

frecuencia_portadora = 1000
frecuencia_mensaje = 800
amplitud_mensaje = 1
amplitud_portadora = 1
duracion = 1
frecuencia_muestreo = 100000
sensibilidad_frecuencia = 75  # Hz/V
frecuencia_portadora_audio = 10000
frecuencia_muestreo_audio = 1000

x = np.linspace(0, duracion, int(frecuencia_muestreo * duracion), endpoint=False)
senal_sinusoidal = amplitud_mensaje * np.sin(2 * np.pi * frecuencia_mensaje * x)

sample_rate, audio_data = wavfile.read("audio_input.wav")
if audio_data.ndim > 1:
    audio_data = audio_data.mean(axis=1)

# A float en [-1, 1]
audio_data = audio_data.astype(np.float32)
tiempo = np.linspace(0, len(audio_data) / sample_rate, num=len(audio_data))

# Graficar
fig, axs = plt.subplots(4, 1, figsize=(12, 6))
axs[0].plot(x, senal_sinusoidal)
axs[0].set_title("Señal M1 (Sinusoidal)")
axs[0].set_xlabel("Tiempo [s]")
axs[0].set_ylabel("Amplitud")
axs[0].grid()
axs[1].plot(tiempo, audio_data, color='b')
axs[1].set_xlabel("Tiempo [s]")
axs[1].set_ylabel("Amplitud")
axs[1].set_title("Forma de onda del archivo WAV")
axs[1].grid(True)
axs[2].plot(fftfreq(len(senal_sinusoidal), 1/frecuencia_muestreo), np.abs(fft(senal_sinusoidal)))
axs[2].set_title("Espectro de la señal Sinusoidal (FFT)")
axs[2].set_xlabel("Frecuencia [Hz]")
axs[2].set_ylabel("Magnitud")
axs[2].grid(True)
axs[3].plot(fftfreq(len(audio_data), 1/sample_rate), np.abs(fft(audio_data)))
axs[3].set_title("Espectro de la señal de audio (FFT)")
axs[3].set_xlabel("Frecuencia [Hz]")
axs[3].set_ylabel("Magnitud")
axs[3].grid(True)
plt.show()

# IMPLEMENTAR MODULACIÓN AM

senal_sinusoidal_modulada_am = smg.generate_am_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, frecuencia_muestreo).signal_t
senal_audio_modulada_am = smg.generate_am_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, frecuencia_muestreo_audio).signal_t

fig, axs = plt.subplots(4, 1, figsize=(12, 6))
axs[0].plot(x, senal_sinusoidal_modulada_am)
axs[0].set_title("Señal M1 (Sinusoidal) Modulada en AM")
axs[0].set_xlabel("Tiempo [s]")
axs[0].set_ylabel("Amplitud")
axs[0].grid()
axs[1].plot(tiempo, senal_audio_modulada_am, color='b')
axs[1].set_xlabel("Tiempo [s]")
axs[1].set_ylabel("Amplitud")
axs[1].set_title("Forma de onda del archivo WAV Modulada en AM")
axs[1].grid(True)
senal_sinusoidal_modulada_am_f = smg.generate_am_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, frecuencia_muestreo).signal_f
senal_audio_modulada_am_f = smg.generate_am_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, frecuencia_muestreo_audio).signal_f
axs[2].plot(senal_sinusoidal_modulada_am_f[0], senal_sinusoidal_modulada_am_f[1])
axs[2].set_title("Señal M1 (Sinusoidal) Modulada en AM")
axs[2].set_xlabel("Frecuencia [f]")
axs[2].set_ylabel("Amplitud")
axs[2].grid()
axs[3].plot(senal_audio_modulada_am_f[0], senal_audio_modulada_am_f[1], color='b')
axs[3].set_xlabel("Frecuencia [f]")
axs[3].set_ylabel("Amplitud")
axs[3].set_title("Forma de onda del archivo WAV Modulada en AM")
axs[3].grid(True)
plt.show()

# IMPLEMENTAR MODULACIÓN FM

senal_sinusoidal_modulada_fm = smg.generate_fm_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_frecuencia, frecuencia_muestreo).signal_t
senal_audio_modulada_fm = smg.generate_fm_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, sensibilidad_frecuencia, frecuencia_muestreo_audio).signal_t
fig, axs = plt.subplots(4, 1, figsize=(12, 6))
axs[0].plot(x, senal_sinusoidal_modulada_fm)
axs[0].set_title("Señal M1 (Sinusoidal) Modulada en FM")
axs[0].set_xlabel("Tiempo [s]")
axs[0].set_ylabel("Amplitud")
axs[0].grid()
axs[1].plot(tiempo, senal_audio_modulada_fm, color='b')
axs[1].set_xlabel("Tiempo [s]")
axs[1].set_ylabel("Amplitud")
axs[1].set_title("Forma de onda del archivo WAV Modulada en FM")
axs[1].grid(True)
# Espectro
senal_sinusoidal_modulada_fm_f = smg.generate_fm_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_frecuencia, frecuencia_muestreo).signal_f
senal_audio_modulada_fm_f = smg.generate_fm_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, sensibilidad_frecuencia, frecuencia_muestreo_audio).signal_f
axs[2].plot(senal_sinusoidal_modulada_fm_f[0], senal_sinusoidal_modulada_fm_f[1])
axs[2].set_title("Espectro de la señal Sinusoidal FM (FFT)")
axs[2].set_xlabel("Frecuencia [Hz]")
axs[2].set_ylabel("Magnitud")
axs[2].grid(True)
axs[3].plot(senal_audio_modulada_fm_f[0], senal_audio_modulada_fm_f[1])
axs[3].set_title("Espectro de la señal de audio FM (FFT)")
axs[3].set_xlabel("Frecuencia [Hz]")
axs[3].set_ylabel("Magnitud")
axs[3].grid(True)
plt.tight_layout()
plt.show()


# IMPLEMENTAR MODULACIÓN PM

senal_sinusoidal_modulada_pm = smg.generate_pm_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_fase=1, frecuencia_muestreo=frecuencia_muestreo).signal_t
senal_audio_modulada_pm = smg.generate_pm_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, sensibilidad_fase=1, frecuencia_muestreo=frecuencia_muestreo_audio).signal_t
fig, axs = plt.subplots(4, 1, figsize=(12, 6))
axs[0].plot(x, senal_sinusoidal_modulada_pm)
axs[0].set_title("Señal M1 (Sinusoidal) Modulada en PM")
axs[0].set_xlabel("Tiempo [s]")
axs[0].set_ylabel("Amplitud")
axs[0].grid()
axs[1].plot(tiempo, senal_audio_modulada_pm, color='b')
axs[1].set_xlabel("Tiempo [s]")
axs[1].set_ylabel("Amplitud")
axs[1].set_title("Forma de onda del archivo WAV Modulada en PM")
axs[1].grid(True)
# Espectro
senal_sinusoidal_modulada_pm_f = smg.generate_pm_modulation(senal_sinusoidal, x, amplitud_portadora, frecuencia_portadora, sensibilidad_fase=5, frecuencia_muestreo=frecuencia_muestreo).signal_f
senal_audio_modulada_pm_f = smg.generate_pm_modulation(audio_data/np.max(np.abs(audio_data)), tiempo, amplitud_portadora, frecuencia_portadora_audio, sensibilidad_fase=5, frecuencia_muestreo=frecuencia_muestreo_audio).signal_f
axs[2].plot(senal_sinusoidal_modulada_pm_f[0], senal_sinusoidal_modulada_pm_f[1])
axs[2].set_title("Espectro de la señal Sinusoidal PM (FFT)")
axs[2].set_xlabel("Frecuencia [Hz]")
axs[2].set_ylabel("Magnitud")
axs[2].grid(True)
axs[3].plot(senal_audio_modulada_pm_f[0], senal_audio_modulada_pm_f[1])
axs[3].set_title("Espectro de la señal de audio PM (FFT)")
axs[3].set_xlabel("Frecuencia [Hz]")
axs[3].set_ylabel("Magnitud")
axs[3].grid(True)
plt.tight_layout()
plt.show()
