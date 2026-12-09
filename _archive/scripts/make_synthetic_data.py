"""Generate small SYNTHETIC NMED data in the exact format src/eegmusic/datasets/nmed.py expects.
Used only to verify the training pipeline end-to-end on the GPU (not real data)."""
import os, numpy as np, scipy.io
from scipy.io import wavfile

BASE = 'C:/EEG_To_Music/data/NMED'
SR = 16000
DUR_SEC = 35
NSUBS = 2
NCH = 125
TSAMP = 4000  # eeg samples (~32s @125Hz) -> enough windows for both pretrain(1000/800) and align(125/125)

def write_wav(path, freq):
    t = np.arange(int(SR*DUR_SEC))/SR
    wav = (0.3*np.sin(2*np.pi*freq*t)).astype(np.float32)
    wavfile.write(path, SR, wav)

def make_T():
    songs = {'first_fires':21, 'oino':22, 'tiptoes':23}
    os.makedirs(f'{BASE}/T/music', exist_ok=True)
    os.makedirs(f'{BASE}/T/data_processed', exist_ok=True)
    for name, sid in songs.items():
        write_wav(f'{BASE}/T/music/{name}.wav', 220+(sid-21)*60)
        data = (np.random.randn(NCH, TSAMP, NSUBS).astype(np.float32))*1e-5
        subs = np.array([[f'S0{i+1}'] for i in range(NSUBS)], dtype=object)
        scipy.io.savemat(f'{BASE}/T/data_processed/eeg{sid}.mat',
                         {f'subs{sid}': subs, f'data{sid}': data})

def make_H():
    # H keys carry repeat suffix from filename token; filename eeg{N}_a.mat -> repeat_id='a.mat'
    songs = {'ainvayi_ainvayi':21, 'daaru_desi':22}
    os.makedirs(f'{BASE}/H/music', exist_ok=True)
    os.makedirs(f'{BASE}/H/data_processed', exist_ok=True)
    for name, sid in songs.items():
        write_wav(f'{BASE}/H/music/{name}.wav', 300+sid*10)
        data = (np.random.randn(NCH, TSAMP, NSUBS).astype(np.float32))*1e-5
        subs = np.array([[f'S{i+1}'] for i in range(NSUBS)], dtype=object)
        scipy.io.savemat(f'{BASE}/H/data_processed/eeg{sid}_a.mat',
                         {f'subs{sid}_a.mat': subs, f'data{sid}_a.mat': data})

if __name__ == '__main__':
    make_T(); make_H()
    print('synthetic data generated at', BASE)
    # quick structure listing
    for sub in ['T','H']:
        print(' ', sub, 'music:', os.listdir(f'{BASE}/{sub}/music'))
        print(' ', sub, 'eeg:', os.listdir(f'{BASE}/{sub}/data_processed'))
