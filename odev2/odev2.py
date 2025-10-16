import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import signal
import soundfile as sf
import cv2
import os

class SesIslemeProje:
    
    def __init__(self, ses_dosyasi, dosya_numarasi=1):
        self.dosya_adi = ses_dosyasi
        self.dosya_no = dosya_numarasi
        self.y, self.sr = librosa.load(ses_dosyasi, sr=None)
        self.duration = librosa.get_duration(y=self.y, sr=self.sr)
        self.cikti_klasoru = f"cikti_ses_{dosya_numarasi}"
        os.makedirs(self.cikti_klasoru, exist_ok=True)
        print(f"Ses dosyası yüklendi: {ses_dosyasi}, Örnekleme hızı: {self.sr}, Süre: {self.duration:.2f}s")

    def gurultu_ekle(self, snr_db_list=[10, 15]):
        gurultulu_sinyaller = {}
        sinyal_gucu = np.var(self.y)
        for snr_db in snr_db_list:
            snr_linear = 10 ** (snr_db / 10)
            gurultu_gucu = sinyal_gucu / snr_linear
            gurultu = np.random.normal(0, np.sqrt(gurultu_gucu), len(self.y))
            gurultulu_sinyaller[snr_db] = self.y + gurultu
        
        for snr, sinyal in gurultulu_sinyaller.items():
            sf.write(f'{self.cikti_klasoru}/gurultulu_sinyal_{snr}dB.wav', sinyal, self.sr)
            
        return gurultulu_sinyaller

    def filtre_uygula(self, y_sinyal, filtre_turu='low', kesim=[300, 3000], derece=4):
        nyquist = self.sr / 2
        btype_map = {'low': 'lowpass', 'high': 'highpass', 'band': 'bandpass'}
        
        if filtre_turu in ['low', 'high']:
            Wn = kesim[0]/nyquist if filtre_turu == 'high' else kesim[1]/nyquist
            b, a = signal.butter(derece, Wn, btype=btype_map[filtre_turu])
        elif filtre_turu == 'band':
            Wn = [kesim[0]/nyquist, kesim[1]/nyquist]
            b, a = signal.butter(derece, Wn, btype=btype_map[filtre_turu])
        
        return signal.filtfilt(b, a, y_sinyal)

    def spektrogram_olustur(self, sinyal, baslik="Spektrogram"):
        D = librosa.amplitude_to_db(np.abs(librosa.stft(sinyal)), ref=np.max)
        plt.figure(figsize=(10,4))
        librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='log')
        plt.colorbar(format='%+2.0f dB')
        plt.title(baslik)
        plt.tight_layout()
        plt.savefig(f'{self.cikti_klasoru}/{baslik.replace(" ", "_")}.png', dpi=300)
        plt.close()
        return D

    def spektrogram_3d_ciz(self, spektrogram_data, baslik="Spektrogram_3D"):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        n_fft = 2 * (spektrogram_data.shape[0] - 1)
        time_values = librosa.frames_to_time(np.arange(spektrogram_data.shape[1]), sr=self.sr)
        freq_values = librosa.fft_frequencies(sr=self.sr, n_fft=n_fft)
        
        X, Y = np.meshgrid(time_values, freq_values)
        ax.plot_surface(X, Y, spektrogram_data, cmap='viridis')
        ax.set_title(baslik)
        ax.set_xlabel('Zaman (s)'); ax.set_ylabel('Frekans (Hz)'); ax.set_zlabel('Genlik (dB)')
        plt.savefig(f'{self.cikti_klasoru}/{baslik.replace(" ", "_")}.png', dpi=300)
        plt.close()

    def mfcc_hesapla_ve_gorsellestir(self, sinyal, baslik_oneki="", n_mfcc=13):
        mfccs = librosa.feature.mfcc(y=sinyal, sr=self.sr, n_mfcc=n_mfcc)
        plt.figure(figsize=(10,4))
        librosa.display.specshow(mfccs, sr=self.sr, x_axis='time')
        plt.colorbar()
        plt.title(f"{baslik_oneki} MFCC")
        plt.savefig(f"{self.cikti_klasoru}/{baslik_oneki}_MFCC.png", dpi=300)
        plt.close()

    def chroma_hesapla_ve_gorsellestir(self, sinyal, baslik_oneki=""):
        chroma = librosa.feature.chroma_stft(y=sinyal, sr=self.sr)
        plt.figure(figsize=(10,4))
        librosa.display.specshow(chroma, y_axis='chroma', x_axis='time', sr=self.sr)
        plt.colorbar()
        plt.title(f"{baslik_oneki} Chroma")
        plt.savefig(f"{self.cikti_klasoru}/{baslik_oneki}_Chroma.png", dpi=300)
        plt.close()

def coklu_ses_karistir_ayristir(ses_dosyalar, trials, ana_cikti_klasoru="karisik_ayristirma_ciktilari"):
    sesler_data = [librosa.load(d, sr=None) for d in ses_dosyalar]
    sesler_raw = [s[0] for s in sesler_data]
    sr = sesler_data[0][1]

    max_len = max([len(s) for s in sesler_raw])
    sesler = [np.pad(s, (0, max_len - len(s)), 'constant') for s in sesler_raw]
    karisik = np.sum(sesler, axis=0)
    
    for trial in trials:
        trial_adi, ayristirma_bandlari = trial['name'], trial['bands']
        cikti_klasoru = os.path.join(ana_cikti_klasoru, trial_adi)
        os.makedirs(cikti_klasoru, exist_ok=True)
        
        sf.write(f'{cikti_klasoru}/karisik_ses.wav', karisik, sr)
        
        D_karisik = librosa.amplitude_to_db(np.abs(librosa.stft(karisik)), ref=np.max)
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(D_karisik, sr=sr, x_axis='time', y_axis='log')
        plt.colorbar(format='%+2.0f dB'); plt.title(f"Karışık Sinyal Spektrogramı")
        plt.savefig(f'{cikti_klasoru}/karisik_ses_spektrogram.png', dpi=300); plt.close()
        
        print(f"\n--- Deneme: '{trial_adi}' ---")
        print(f"Karışık sinyal ve spektrogramı '{cikti_klasoru}' klasörüne kaydedildi.")

        for i, band in enumerate(ayristirma_bandlari):
            nyq, (f1, f2) = sr / 2.0, band
            btype = 'lowpass' if f1 == 0 else ('highpass' if f2 >= nyq else 'bandpass')
            Wn = f2/nyq if btype == 'lowpass' else (f1/nyq if btype == 'highpass' else [f1/nyq, f2/nyq])
            b, a = signal.butter(4, Wn, btype=btype)
            ayrik = signal.filtfilt(b, a, karisik)
            
            sf.write(f'{cikti_klasoru}/ayristirilmis_ses_{i+1}_{f1}-{f2}Hz.wav', ayrik, sr)
            
            D_ayrik = librosa.amplitude_to_db(np.abs(librosa.stft(ayrik)), ref=np.max)
            plt.figure(figsize=(10, 4))
            librosa.display.specshow(D_ayrik, sr=sr, x_axis='time', y_axis='log')
            plt.colorbar(format='%+2.0f dB'); plt.title(f"Ayrıştırılmış Sinyal {i+1} ({f1}-{f2}Hz) Spektrogramı")
            plt.savefig(f'{cikti_klasoru}/ayristirilmis_ses_{i+1}_spektrogram.png', dpi=300); plt.close()
            
        print(f"Ayrıştırılmış sinyaller ve spektrogramları kaydedildi.")


if __name__ == "__main__":
    ses_dosyalar = ["22253059_kayit1.wav", "22253059_kayit2.wav"]
    
    for i, dosya in enumerate(ses_dosyalar, 1):
        print(f"\n{'='*15} {dosya} İŞLENİYOR {'='*15}")
        ses = SesIslemeProje(dosya, dosya_numarasi=i)
        
        gurultulu_sinyaller = ses.gurultu_ekle(snr_db_list=[10])
        ornek_gurultulu_sinyal = gurultulu_sinyaller[10]
        
        print("Filtreler uygulanıyor ve ses dosyaları kaydediliyor...")
        lpf = ses.filtre_uygula(ornek_gurultulu_sinyal, 'low', kesim=[0, 1000])
        hpf = ses.filtre_uygula(ornek_gurultulu_sinyal, 'high', kesim=[1000, ses.sr/2])
        bpf = ses.filtre_uygula(ornek_gurultulu_sinyal, 'band', kesim=[800, 2500])
        
        sf.write(f'{ses.cikti_klasoru}/filtrelenmis_lpf.wav', lpf, ses.sr)
        sf.write(f'{ses.cikti_klasoru}/filtrelenmis_hpf.wav', hpf, ses.sr)
        sf.write(f'{ses.cikti_klasoru}/filtrelenmis_bpf.wav', bpf, ses.sr)

        print("2D Spektrogramlar oluşturuluyor...")
        D_orijinal = ses.spektrogram_olustur(ses.y, baslik="Orijinal Sinyal Spektrogram")
        D_gurultulu = ses.spektrogram_olustur(ornek_gurultulu_sinyal, baslik="Gurultulu Sinyal Spektrogram")
        D_lpf = ses.spektrogram_olustur(lpf, baslik="LPF Sinyal Spektrogram")
        D_hpf = ses.spektrogram_olustur(hpf, baslik="HPF Sinyal Spektrogram")
        D_bpf = ses.spektrogram_olustur(bpf, baslik="BPF Sinyal Spektrogram")

        print("3D Spektrogramlar oluşturuluyor...")
        ses.spektrogram_3d_ciz(D_orijinal, baslik="Orijinal 3D Spektrogram")
        ses.spektrogram_3d_ciz(D_gurultulu, baslik="Gurultulu 3D Spektrogram")
        ses.spektrogram_3d_ciz(D_lpf, baslik="LPF 3D Spektrogram")
        ses.spektrogram_3d_ciz(D_hpf, baslik="HPF 3D Spektrogram")
        ses.spektrogram_3d_ciz(D_bpf, baslik="BPF 3D Spektrogram")
        
        print("MFCC ve Chroma görselleri tüm sinyal tipleri için oluşturuluyor...")
        sinyal_listesi = {"Orijinal": ses.y, "Gurultulu": ornek_gurultulu_sinyal, "LPF": lpf, "HPF": hpf, "BPF": bpf}
        for ad, sinyal_data in sinyal_listesi.items():
            ses.mfcc_hesapla_ve_gorsellestir(sinyal_data, baslik_oneki=ad)
            ses.chroma_hesapla_ve_gorsellestir(sinyal_data, baslik_oneki=ad)

    sr_temp = librosa.get_samplerate(ses_dosyalar[0])
    karistirma_denemeleri = [
        {"name": "trial_2_bant_ayirma", "bands": [(0, 1500), (1500, sr_temp/2-1)]},
        {"name": "trial_3_bant_ayirma", "bands": [(0, 800), (800, 3000), (3000, sr_temp/2-1)]}
    ]
    coklu_ses_karistir_ayristir(ses_dosyalar, trials=karistirma_denemeleri)

    print(f"\n{'='*15} TÜM İŞLEMLER BAŞARIYLA TAMAMLANDI {'='*15}")