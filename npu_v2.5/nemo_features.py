"""
NeMo log-mel features in plain numpy (what Citrinet / NeMo CTC models were trained on).

features(audio, frames) -> (80, frames) float32, fixed width. The clip is padded with a little
noise (not zeros) to exactly `frames` frames: a model with a fixed input length sees the
padding as quiet room tone, which it handles; zero-padded features made the error rate 3x worse.
"""

import numpy as np

SR=16000; N_FFT=512; WIN=400; HOP=160; N_MELS=80; PREEMPH=0.97; LOG_GUARD=2**-24

def _hz_to_mel(f):
    f=np.asarray(f,dtype=np.float64); lin=f/(200/3); logstep=np.log(6.4)/27.0
    return np.where(f>=1000, 15+np.log(np.maximum(f,1e-9)/1000)/logstep, lin)
def _mel_to_hz(m):
    m=np.asarray(m,dtype=np.float64); logstep=np.log(6.4)/27.0
    return np.where(m>=15, 1000*np.exp(logstep*(m-15)), (200/3)*m)

def mel_filters():
    """librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0, fmax=8000, slaney norm)"""
    freqs=np.linspace(0,SR/2,N_FFT//2+1)
    pts=_mel_to_hz(np.linspace(_hz_to_mel(0),_hz_to_mel(SR/2),N_MELS+2))
    fdiff=np.diff(pts); ramps=pts[:,None]-freqs[None,:]
    lower=-ramps[:-2]/fdiff[:-1,None]; upper=ramps[2:]/fdiff[1:,None]
    w=np.maximum(0,np.minimum(lower,upper))
    w*= (2.0/(pts[2:N_MELS+2]-pts[:N_MELS]))[:,None]
    return w.astype(np.float32)
_MEL=mel_filters()
_WIN=np.hanning(WIN+1)[:-1].astype(np.float32)  # periodic hann

PAD_NOISE = 0.003  # RMS of the padding
_RNG = np.random.default_rng(0)


def features(audio, frames):
    """audio mono 16 kHz float -> (80, frames) log-mel, normalised per mel bin over the whole window."""
    x=np.asarray(audio,dtype=np.float32)
    room = frames * HOP - 1
    x = x[:room]
    x = np.concatenate([x, _RNG.normal(0, PAD_NOISE, room - len(x)).astype(np.float32)])
    x=np.concatenate([x[:1],x[1:]-PREEMPH*x[:-1]])
    n=len(x)//HOP+1
    xp=np.pad(x,(N_FFT//2,N_FFT//2),mode="reflect")
    win=np.zeros(N_FFT,np.float32); off=(N_FFT-WIN)//2; win[off:off+WIN]=_WIN
    idx=np.arange(n)[:,None]*HOP+np.arange(N_FFT)[None,:]
    spec=np.fft.rfft(xp[idx]*win,axis=1)
    mel=(np.abs(spec)**2)@_MEL.T
    logm=np.log(mel+LOG_GUARD).T  # (80,n)
    f=(logm-logm.mean(1,keepdims=True))/(logm.std(1,ddof=1,keepdims=True)+1e-5)
    return f.astype(np.float32)  # (80, frames): n == frames by construction
