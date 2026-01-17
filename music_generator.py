# TASK 3: Music Generation with AI using LSTM
# CodeAlpha Artificial Intelligence Internship

import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -----------------------------
# Step 1: Load and Preprocess MIDI Data
# -----------------------------
notes = []

midi = converter.parse("midi_data/sample.mid")
parts = instrument.partitionByInstrument(midi)

if parts:
    notes_to_parse = parts.parts[0].recurse()
else:
    notes_to_parse = midi.flat.notes

for element in notes_to_parse:
    if isinstance(element, note.Note):
        notes.append(str(element.pitch))
    elif isinstance(element, chord.Chord):
        notes.append('.'.join(str(n) for n in element.normalOrder))

# -----------------------------
# Step 2: Prepare Sequences
# -----------------------------
sequence_length = 100
pitch_names = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(pitch_names)}

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]
    network_input.append([note_to_int[n] for n in sequence_in])
    network_output.append(note_to_int[sequence_out])

n_patterns = len(network_input)

network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
network_input = network_input / float(len(pitch_names))
network_output = to_categorical(network_output)

# -----------------------------
# Step 3: Build LSTM Model
# -----------------------------
model = Sequential()
model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(256))
model.add(Dense(256))
model.add(Dense(len(pitch_names), activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam')

# -----------------------------
# Step 4: Train Model
# -----------------------------
model.fit(network_input, network_output, epochs=50, batch_size=64)

# -----------------------------
# Step 5: Generate Music
# -----------------------------
start = np.random.randint(0, len(network_input) - 1)
pattern = network_input[start]
prediction_output = []

for _ in range(200):
    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction_input = prediction_input / float(len(pitch_names))

    prediction = model.predict(prediction_input, verbose=0)
    index = np.argmax(prediction)
    result = pitch_names[index]
    prediction_output.append(result)

    pattern = np.append(pattern, index)
    pattern = pattern[1:]

# -----------------------------
# Step 6: Convert to MIDI
# -----------------------------
offset = 0
output_notes = []

for pattern in prediction_output:
    if '.' in pattern or pattern.isdigit():
        chord_notes = []
        for n in pattern.split('.'):
            new_note = note.Note(int(n))
            new_note.storedInstrument = instrument.Piano()
            chord_notes.append(new_note)
        new_chord = chord.Chord(chord_notes)
        new_chord.offset = offset
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)
    offset += 0.5

midi_stream = stream.Stream(output_notes)
midi_stream.write("midi", fp="generated_music.mid")

print("Music generated and saved as generated_music.mid")