import os
import datetime as dt
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import matplotlib.ticker as mtick
from scipy.io import wavfile

mpl.rcParams["toolbar"] = "None"
os.makedirs("/home/jonelis/Projects/python_audio_analyzer/saved", exist_ok=True)

path = "/home/jonelis/Downloads/2026-05-08-04-59-57.wav" #Selecting the file from disk
sample_rate, audio_data = wavfile.read(path)
def get_start_time_from_filename(wav_path):
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    return dt.datetime.strptime(stem, "%Y-%m-%d-%H-%M-%S")

start_time = get_start_time_from_filename(path) #getting the timestamp of recording start from the file

parts = 3; #number of chunk divisions
spl_offset = 128 #constant for conversion to SPL according to the microphones sensitivity

def hms(seconds: int) -> str:    return f"{seconds//3600}:{seconds%3600//60:02d}:{seconds%60:02d}"

def get_chunk_data(audio_data, i, t_offset, parts):

    start_index = i
    end_index = start_index + 1;
    prep_offset = t_offset * sample_rate;
    start_len= len(audio_data)//parts * start_index
    if i == 0:
        start_len = start_len + prep_offset
    end_len = len(audio_data)//parts * end_index
    if i == parts - 1:
        end_len = len(audio_data)
    else:
        end_len = len(audio_data) // parts * end_index
    audio_data_chunk = audio_data[start_len:end_len]
    start_dt = start_time + dt.timedelta(seconds=start_len / sample_rate)
    end_dt = start_time + dt.timedelta(seconds=end_len / sample_rate)
    #chunk division math on the audio data array in order to get the correct audio sections for a chunk
    
    Pxx, freqs, bins, im = plt.specgram(audio_data_chunk, NFFT=512, Fs=sample_rate, cmap="inferno")
    # creating a spectrogram with a reasonable fourier transform resolution
    
    im.set_clim(vmin=np.percentile(10 * np.log10(Pxx + 1e-12), 5), vmax=np.percentile(10 * np.log10(Pxx + 1e-12), 99))
    # makes the changes in the spectrogram more visible, excluding some extreme values

    plt.xlabel("Time (H:M:S)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Spectrogram, date: {start_time}, chunk: {i}")
    plt.ylim(20, 16020)
    plt.yticks(np.arange(20, 16021, 500), fontsize=8)
    plt.xticks(np.arange(0, bins.max(), 60), fontsize=8)
    def fmt_hms(x, pos):
        t = (start_dt.hour * 3600 + start_dt.minute * 60 + start_dt.second + x) % (24*3600)
        return f"{int(t//3600):02d}:{int(t%3600//60):02d}:{int(t%60):02d}"
    ax = plt.gca()
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(fmt_hms))
    ax.tick_params(axis='x', rotation=90)
    arrivals = ['06:30', '08:15']
    departures = ['06:15', '07:40']
    for label in plt.gca().get_xticklabels():
        for arrival in arrivals:
            if arrival in label.get_text():
                label.set_color('red')
        for departure in departures:
            if departure in label.get_text():
                label.set_color('blue')
    #adjustiong the spectrogram labels
    
    plt.text(
        0.01, 0.98,
        f"Start: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        transform=plt.gca().transAxes,
        ha="left", va="top", color="cyan"
    )
    
    plt.text(
        0.01, 0.96,
        f"End:   {end_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        transform=plt.gca().transAxes,
        ha="left", va="top", color="cyan"
    )

    plt.text(
        0.01, 0.92,
        f"Length:   {hms((end_dt-start_dt).seconds)}",
        transform=plt.gca().transAxes,
        ha="left", va="top", color="cyan"
    )
    #Text for timestamps

    cbar = plt.colorbar(im)
    cbar.set_label("Sound level [dB_SPL] ± 3db")
    vmin, vmax = cbar.mappable.get_clim()
    ticks = np.arange(np.ceil(vmin), np.floor(vmax) + 1, 1)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t + spl_offset:.0f}" for t in ticks])
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
    # creating a db_spl reference colorbar for clarity
    
    plt.gcf().set_size_inches(19.2, 10.8)
    nowtime = dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    plt.savefig(f"/home/jonelis/Projects/python_audio_analyzer/saved/spectrogram_{i:03d}_{nowtime}.png", dpi=300, bbox_inches="tight")
    print("Saved !")
    del Pxx, freqs, bins, im
    plt.clf()
    plt.close('all')
    import gc
    gc.collect()
    #saving the spectrogram in a png format to the selected directory, and clearing memory

for i in range(0,parts+1, 1): 

    get_chunk_data(audio_data, i, 2*60, parts + 1)
    
# processing the data in chunks to save memory and prevent crashes
