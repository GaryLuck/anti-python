import numpy as np
import sys

def generate_sine_wave(frequency, sample_rate, duration):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    y = np.sin(2 * np.pi * frequency * t)
    return t, y

def generate_square_wave(frequency, sample_rate, duration):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    y = np.sign(np.sin(2 * np.pi * frequency * t))
    return t, y

def generate_sawtooth_wave(frequency, sample_rate, duration):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # create a sawtooth wave from -1 to 1
    y = 2 * (t * frequency - np.floor(t * frequency + 0.5))
    return t, y

def compute_fft(y, sample_rate):
    n = len(y)
    fft_vals = np.fft.fft(y)
    fft_mag = np.abs(fft_vals)[:n//2] * 2 / n  # Magnitude spectrum
    freqs = np.fft.fftfreq(n, 1/sample_rate)[:n//2]
    return freqs, fft_mag

def plot_ascii(y_values, title, height=15, width=70):
    print(f"\n  === {title} ===\n")
    
    min_y = np.min(y_values)
    max_y = np.max(y_values)
    range_y = max_y - min_y if max_y != min_y else 1.0
    
    # Grid initialization
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    
    # Normalize and plot points
    # We want to map indices 0..len(y_values)-1 to 0..width-1
    # And y values to 0..height-1
    
    x_indices = np.linspace(0, len(y_values) - 1, width).astype(int)
    
    for col, idx in enumerate(x_indices):
        val = y_values[idx]
        normalized_val = (val - min_y) / range_y
        row = int(normalized_val * (height - 1))
        # Invert row because row 0 is top
        row = (height - 1) - row
        if 0 <= row < height:
            grid[row][col] = '*'
            
    # Print the plot with axes
    # Y-axis labels only at top, middleish, bottom
    
    for i in range(height):
        row_val = max_y - (i / (height - 1)) * range_y
        label = f"{row_val:7.2f} |" if i == 0 or i == height - 1 or i == height // 2 else "        |"
        print(f"{label}{''.join(grid[i])}")
        
    print(" " * 8 + "+" + "-" * width)

def main():
    rate = 1000  # Sampling rate
    duration = 0.1  # Duration in seconds
    freq = 20    # Frequency of the wave
    
    while True:
        print("\nFourier Transform Demo")
        print("1. Sine Wave")
        print("2. Square Wave")
        print("3. Sawtooth Wave")
        print("4. Quit")
        
        choice = input("Select an option: ")
        
        if choice == '1':
            t, y = generate_sine_wave(freq, rate, duration)
            title_time = "Time Domain - Sine Wave"
            title_freq = "Frequency Domain - Sine Wave (magnitude)"
        elif choice == '2':
            t, y = generate_square_wave(freq, rate, duration)
            title_time = "Time Domain - Square Wave"
            title_freq = "Frequency Domain - Square Wave (magnitude)"
        elif choice == '3':
            t, y = generate_sawtooth_wave(freq, rate, duration)
            title_time = "Time Domain - Sawtooth Wave"
            title_freq = "Frequency Domain - Sawtooth Wave (magnitude)"
        elif choice == '4':
            print("Exiting...")
            sys.exit()
        else:
            print("Invalid value. Please try again.")
            continue
            
        # Plot Time Domain
        plot_ascii(y, title_time)
        
        # Compute and Plot Frequency Domain
        xf, yf = compute_fft(y, rate)
        
        # Taking only the first part of FFT relevant for display (e.g., first 50 bins or up to scale)
        # To make it look nice in ASCII width, we might want to limit the frequency range shown
        # The wave is 20Hz. The FFT will have a spike at 20Hz.
        # Max freq is rate/2 = 500Hz.
        # If we show all 500Hz in 70 chars, resolution is poor but the spike will show.
        
        # Let's limit view to 0-100Hz to show the harmonics clearly for square/sawtooth
        mask = xf <= 150
        plot_ascii(yf[mask], title_freq)

if __name__ == "__main__":
    main()
