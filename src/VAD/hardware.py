import sounddevice as sd

print("Available Microphone Devices:")
devices = sd.query_devices()

for index, device in enumerate(devices):
    if device['max_input_channels'] > 0:
        print(f"Device ID {index}: {device['name']} (Inputs: {device['max_input_channels']})")