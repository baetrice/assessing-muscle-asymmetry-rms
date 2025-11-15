import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


################################################################################
#                  CLASS AND FUNCTION DEFINITIONS
################################################################################

class loadData:
    def __init__(self, dataDirectory):
        self.dataDirectory = dataDirectory

    def load_data(self, filename):
        """
        Loads a single .npy file and returns its contents as a numpy array.
        """
        data = np.load(filename)
        return data

    #

    def preprocess_data(self, data, sampling_rate=512, lowcut=30, highcut=150):
        """
        Clean and preprocess sEMG data to address noise, missing values, and artifacts.
        1) Replace NaNs with 0.
        2) Remove spikes (channel-specific threshold).
        3) Apply a bandpass filter (lowcut–highcut).
        4) Normalize each channel.
        """
        import numpy as np
        from scipy.signal import butter, filtfilt

        def bandpass_filter(signal, lowcut, highcut, fs, order=4):
            nyquist = 0.5 * fs
            low = lowcut / nyquist
            high = highcut / nyquist
            b, a = butter(order, [low, high], btype='band')
            return filtfilt(b, a, signal)

        def remove_spikes(signal, threshold_factor=1):
            """Remove spikes in a single channel using mean ± threshold_factor * std."""
            mean_val = np.mean(signal)
            std_val = np.std(signal)
            upper_thresh = mean_val + threshold_factor * std_val
            lower_thresh = mean_val - threshold_factor * std_val

            # Find where signal crosses thresholds
            spike_indices = np.where((signal > upper_thresh) | (signal < lower_thresh))[0]

            # Replace spike points; here we replace them with the average of neighbors
            for idx in spike_indices:
                if 1 < idx < len(signal) - 1:
                    # Use the average of the neighboring samples
                    signal[idx] = (signal[idx - 1] + signal[idx + 1]) / 2.0

            return signal

        preprocessed_data = []
        for channel in data:
            # 1) Replace NaNs with zero
            channel = np.nan_to_num(channel)

            # 2) Remove spikes for this channel
            channel_spike_free = remove_spikes(channel)

            # 3) Apply bandpass filter
            filtered = bandpass_filter(channel_spike_free, lowcut, highcut, sampling_rate)

            # 4) Normalize
            max_amplitude = np.max(np.abs(filtered))
            if max_amplitude > 0:
                normalized = filtered / max_amplitude
            else:
                normalized = filtered

            preprocessed_data.append(normalized)

        return np.array(preprocessed_data)

    #

    def calculate_rms(self, data, window_size=512, overlap=256, sampling_rate=512):
        """
        Calculate the RMS for each channel in smaller overlapping windows.
        """
        rms_values = []
        step = window_size - overlap  # Step size between windows
        for channel in data:
            channel_rms = []
            for start in range(0, len(channel) - window_size + 1, step):
                window = channel[start:start + window_size]
                val_rms = np.sqrt(np.mean(np.square(window)))
                channel_rms.append(val_rms)
            rms_values.append(channel_rms)
        return rms_values

    def calculate_isemg(self, data, window_size=512, overlap=256):
        """
        Calculate the Integrated Square-root EMG (ISEMG) for each channel.

        Parameters:
            data: 2D numpy array (channels x samples)
            window_size: The size of each window for integration
            overlap: The overlap between consecutive windows

        Returns:
            A list of ISEMG values for each channel.
        """
        isemg_values = []
        step = window_size - overlap  # Step size between windows

        for channel in data:
            channel_isemg = []
            for start in range(0, len(channel) - window_size + 1, step):
                window = channel[start:start + window_size]
                # ISEMG calculation: sum of sqrt of abs(signal) over the window
                isemg = np.sum(np.sqrt(np.abs(window)))
                channel_isemg.append(isemg)
            isemg_values.append(channel_isemg)

        return isemg_values

    def calculate_aiemg(self, data, frame_size=100, shift=12.5, sampling_rate=512):
        """
        Calculate the Averaged Integrated EMG (AIEMG) for each channel.

        Parameters:
            data: 2D numpy array (channels x samples)
            frame_size: The size of each frame in milliseconds (e.g., 100 ms)
            shift: The shift between consecutive frames in milliseconds (e.g., 12.5 ms)
            sampling_rate: Sampling rate of the signal in Hz (e.g., 512 Hz)

        Returns:
            A list of AIEMG values for each channel.
        """
        import numpy as np
        from scipy.signal import windows

        # Convert frame size and shift to number of samples
        frame_samples = int(frame_size * sampling_rate / 1000)
        shift_samples = int(shift * sampling_rate / 1000)

        aiemg_values = []

        for channel in data:
            channel_aiemg = []
            num_samples = len(channel)

            # Apply Hamming window
            hamming_window = windows.hamming(frame_samples)

            for start in range(0, num_samples - frame_samples + 1, shift_samples):
                # Extract the frame
                frame = channel[start:start + frame_samples]

                # Calculate IEMG (sum of absolute values)
                iemg = np.sum(np.abs(frame))

                # Apply Hamming window to IEMG
                weighted_iemg = iemg * np.mean(hamming_window)

                channel_aiemg.append(weighted_iemg)

            # Take the average over all frames for AIEMG
            aiemg = np.mean(channel_aiemg)
            aiemg_values.append(aiemg)

        return aiemg_values


def plot_signals(data, title, channels=None):
    if channels is None:
        channels = range(len(data))

    time = range(len(data[0]))  # Assuming all channels have the same length

    plt.figure(figsize=(12, len(channels) * 3))
    plt.suptitle(title, fontsize=16)

    for i, ch in enumerate(channels):
        plt.subplot(len(channels), 1, i + 1)
        plt.plot(time, data[ch], label=f"Channel {ch + 1}")
        plt.ylabel(f"Channel {ch + 1}")
        plt.grid(True)
        plt.legend(loc="upper right", fontsize=8)

    plt.xlabel("Time (samples)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def plot_rms(rms_values, window_size, overlap, sampling_rate, foot_label="Unknown"):
    """
    Plot RMS values for each channel over time with a label for the foot (left or right).
    """
    time_windows = np.arange(len(rms_values[0])) * (window_size - overlap) / sampling_rate
    plt.figure(figsize=(12, 8))
    for i, channel_rms in enumerate(rms_values):
        plt.plot(time_windows, channel_rms, label=f"Channel {i + 1}")
    plt.title(f"RMS Values Across Windows ({foot_label})", fontsize=16)
    plt.xlabel("Time (s)", fontsize=14)
    plt.ylabel("RMS", fontsize=14)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_isemg(isemg_values, window_size, overlap, sampling_rate, foot_label="Unknown"):
    time_windows = np.arange(len(isemg_values[0])) * (window_size - overlap) / sampling_rate
    plt.figure(figsize=(12, 8))
    for i, channel_isemg in enumerate(isemg_values):
        plt.plot(time_windows, channel_isemg, label=f"Channel {i + 1}")
    plt.title(f"ISEMG Values Across Windows ({foot_label})", fontsize=16)
    plt.xlabel("Time (s)", fontsize=14)
    plt.ylabel("ISEMG", fontsize=14)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_asymmetry(asymmetry_values, num_channels=8):
    """
    Plot the asymmetry coefficient for each channel pair.
    """
    labels = [f"Channel {i + 1}" for i in range(num_channels)]

    plt.figure(figsize=(10, 6))
    plt.bar(
        range(1, num_channels + 1),  # Index for each bar
        asymmetry_values,  # Asymmetry values to plot
        tick_label=labels  # Labels for each bar
    )
    plt.title("Asymmetry Coefficient Per Channel", fontsize=16)
    plt.xlabel("Channel Pair", fontsize=14)
    plt.ylabel("Asymmetry (%)", fontsize=14)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def group_files_by_pairs(data_directory):
    """
    Group .npy files into (left, right) pairs for the same student/exercise.
    Filenames must follow: Name_Surname_Exercise_side.npy
    where side is 'l' or 'r'.
    """
    file_dict = {}

    for filename in os.listdir(data_directory):
        if filename.endswith('.npy'):
            parts = filename.split('_')
            if len(parts) >= 4:
                # e.g., parts = [Name, Surname, Exercise, side.npy]
                key = '_'.join(parts[:3])  # e.g., "Name_Surname_Exercise"
                side = parts[3].split('.')[0]  # "l" or "r"

                if key not in file_dict:
                    file_dict[key] = {"l": None, "r": None}
                file_dict[key][side] = os.path.join(data_directory, filename)

    # Convert to a list of tuples only if both 'l' and 'r' exist
    paired_files = [
        (key, paths["l"], paths["r"])
        for key, paths in file_dict.items()
        if paths["l"] is not None and paths["r"] is not None
    ]
    return paired_files


def calculate_asymmetry(rms_left, rms_right):
    """
    Calculate the asymmetry coefficient for each channel pair.
    Formula: abs((left - right) / max(left, right)) * 100
    """
    asymmetry = []
    for left, right in zip(rms_left, rms_right):
        asym_val = abs((left - right) / max(left, right)) * 100
        asymmetry.append(asym_val)
    return asymmetry


def classify_asymmetry_for_pair(average_asymmetry):
    """
    Classify the asymmetry for a pair of files based on the average asymmetry.
    """
    if average_asymmetry <= 10:  # Healthy
        return "Class 1 (Healthy)"
    elif average_asymmetry <= 20:  # Mild Asymmetry
        return "Class 2 (Mild Asymmetry)"
    elif average_asymmetry <= 30:  # Moderate Asymmetry"
        return "Class 3 (Moderate Asymmetry)"
    else:  # High Asymmetry
        return "Class 4 (High Asymmetry)"


################################################################################
#                                   MAIN
################################################################################

def main():
    # Set the path to the data
    data_folder = r"C:/Users/Rares/Desktop/Proiect TB/dataset_full"

    # Group files into pairs
    paired_files = group_files_by_pairs(data_folder)
    print(f"Found {len(paired_files)} pairs of files.")

    # Parameters for RMS calculation
    window_size = 512  # e.g., 1 second if the sampling rate is 512 Hz
    overlap = 256  # 50% overlap between windows
    sampling_rate = 512  # Sampling rate (Hz)

    results = []
    loader = loadData(dataDirectory=data_folder)

    for index, (student_exercise, left_file, right_file) in enumerate(paired_files):
        print(f"Processing pair: {student_exercise}")

        # Load data for each foot (only the first 4 channels)
        data_left = loader.load_data(left_file)[:4]
        data_right = loader.load_data(right_file)[:4]

        # Preprocess all 4 channels for each foot
        preprocessed_left = loader.preprocess_data(data_left)
        preprocessed_right = loader.preprocess_data(data_right)

        # Calculate RMS for each foot
        rms_left = loader.calculate_rms(preprocessed_left, window_size, overlap, sampling_rate)
        rms_right = loader.calculate_rms(preprocessed_right, window_size, overlap, sampling_rate)

        # Calculate average RMS
        rms_left_avg = [np.mean(ch) for ch in rms_left]
        rms_right_avg = [np.mean(ch) for ch in rms_right]

        # Calculate ISEMG for each foot
        isemg_left = loader.calculate_isemg(preprocessed_left, window_size, overlap)
        isemg_right = loader.calculate_isemg(preprocessed_right, window_size, overlap)

        # Calculate AIEMG for both left and right data
        aiemg_left = loader.calculate_aiemg(preprocessed_left, frame_size=100, shift=12.5, sampling_rate=512)
        aiemg_right = loader.calculate_aiemg(preprocessed_right, frame_size=100, shift=12.5, sampling_rate=512)

        # Calculate asymmetry coefficients
        asymmetry = calculate_asymmetry(rms_left_avg, rms_right_avg)
        average_asymmetry = np.mean(asymmetry)

        if (index == 0):
            # Plot the first segment (0–40s) for all channels
            print("Plotting the first segment...")
            plot_signals(data_left, title="First Segment (0–40s) - All Channels")

            # Plot the cleaned signals
            plot_signals(preprocessed_left, title="Cleaned and Preprocessed Signals - All Channels")

            # Display the graph with asymmetry coefficients
            plot_asymmetry(asymmetry, num_channels=4)

            # Display RMS for the left foot
            plot_rms(rms_left, window_size, overlap, sampling_rate, foot_label="Left Foot")

            # ISEMG for the left foot
            plot_isemg(isemg_left, window_size, overlap, sampling_rate, foot_label="Left Foot")

        # Classify the pair
        pair_class = classify_asymmetry_for_pair(average_asymmetry)

        # Save the results
        parts = student_exercise.split('_')
        student_name = parts[0] + " " + parts[1]
        exercise_id = parts[2]

        results.append({
            "Student": student_name,
            "Exercise": exercise_id,
            "RMS Left": round(np.mean(rms_left_avg), 4),  # Average RMS on the left
            "RMS Right": round(np.mean(rms_right_avg), 4),  # Average RMS on the right
            "ISEMG Left": round(np.mean([np.mean(ch) for ch in isemg_left]), 4),  # Overall mean ISEMG for left
            "ISEMG Right": round(np.mean([np.mean(ch) for ch in isemg_right]), 4),  # Overall mean ISEMG for right
            "AIEMG Left": round(np.mean(aiemg_left), 4),  # AIEMG for left
            "AIEMG Right": round(np.mean(aiemg_right), 4),  # AIEMG for right
            "Average Asymmetry (%)": round(average_asymmetry, 2),
            "Class": pair_class
        })

        # Save the results in CSV
        # Generate lists from `results` to build the DataFrame
    students = [result["Student"] for result in results]
    exercises = [result["Exercise"] for result in results]
    rms_left = [result["RMS Left"] for result in results]
    rms_right = [result["RMS Right"] for result in results]
    isemg_left_mean = [result["ISEMG Left"] for result in results]
    isemg_right_mean = [result["ISEMG Right"] for result in results]
    aiemg_left_mean = [result["AIEMG Left"] for result in results]
    aiemg_right_mean = [result["AIEMG Right"] for result in results]
    avg_asymmetries = [result["Average Asymmetry (%)"] for result in results]
    classes = [result["Class"] for result in results]

    # Build a dictionary for DataFrame
    df_dict = {
        "Student": students,
        "Exercise": exercises,
        "RMS Left": rms_left,
        "RMS Right": rms_right,
        "ISEMG Left": isemg_left_mean,
        "ISEMG Right": isemg_right_mean,
        "AIEMG Left": aiemg_left_mean,
        "AIEMG Right": aiemg_right_mean,
        "Average Asymmetry (%)": avg_asymmetries,
        "Class": classes
    }

    # Create the DataFrame
    df = pd.DataFrame(df_dict)

    # Save in CSV
    output_csv = "asymmetry_results.csv"  # Save the file in the same folder as the script
    try:
        df.to_csv(output_csv, index=False)  # Save without index
        print(f"Results have been saved in {output_csv}")
    except Exception as e:
        print(f"Error saving CSV file: {e}")


################################################################################
#                               RUN MAIN
################################################################################

if __name__ == "__main__":
    main()
