
from gtts import gTTS  # Import Google Text-to-Speech library
import uuid  # To generate unique file names for audio files
from pydub import AudioSegment  # Library to combine audio files
from pydub.playback import play
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
import numpy as np
from flask import Flask, render_template, request,session,redirect,url_for
import os
import random

app = Flask(__name__)
app.secret_key = 'your_secret_key_here' 

import nltk
nltk.download('words')
from nltk.corpus import words as nltk_words
import nltk
from nltk.corpus import brown
import random

# Make sure to download once
nltk.download('brown')

word_list = nltk_words.words()

# Function to load all text files from a directory
def load_texts_from_directory(directory_path):
    texts = []
    for file_name in os.listdir(directory_path):
        if file_name.endswith('.txt'):  # Process only .txt files
            file_path = os.path.join(directory_path, file_name)
            with open(file_path, 'r', encoding='utf-8') as file:
                texts.extend(file.read().splitlines())
    return texts

# Path to the directory containing text files
directory_path = r'datasets'

# Load text data from the local directory
texts = load_texts_from_directory(directory_path)

# Tokenize text into words
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)
total_words = len(tokenizer.word_index) + 1

# Create input sequences
input_sequences = []
for line in texts:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# Pad sequences
max_sequence_len = max([len(seq) for seq in input_sequences])
input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')

# Split predictors and label
predictors, label = input_sequences[:,:-1], input_sequences[:,-1]
# label = tf.keras.utils.to_categorical(label, num_classes=total_words)
print(f"Number of lines read: {len(texts)}")
print(f"Number of input sequences: {len(input_sequences)}")
print(f"Predictors shape: {predictors.shape}")
print(f"Label shape: {label.shape}")

# During model training
print(f"Batch size: {len(predictors) // 20}")  # Assuming 20 epochs, adjust if different

# # Check if model file exists
# model_path = 'models/trained_model.h5'
# model = load_model(model_path)


def classify_words(letter, tokenizer, max_sequence_len, num_words=10):
    initial, middle, final = [], [], []
    
    for word, index in tokenizer.word_index.items():
        if len(word) >= 3:  # Ensure the word is long enough for middle and final
            if word.startswith(letter) and len(initial) < num_words:
                initial.append(word)
            elif word[1] == letter and len(middle) < num_words:
                middle.append(word)
            elif word[2] == letter and len(final) < num_words:
                final.append(word)
        if len(initial) >= num_words and len(middle) >= num_words and len(final) >= num_words:
            break
    return initial, middle, final


# Function to generate text
def generate_text(seed_text, next_words, model, max_sequence_len):
    generated_words = []
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)
        predicted = np.argmax(predicted_probs, axis=-1)

        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        seed_text += " " + output_word
        generated_words.append(output_word)
    return generated_words

# Function to predict words starting with a given Kannada letter
def predict_words_starting_with(letter, tokenizer, model, max_sequence_len, num_words=5):
    words = []
    for word, index in tokenizer.word_index.items():
        if word.startswith(letter):
            words.append(word)
        if len(words) >= num_words:
            break
    return words


# Function to generate sentences with specific structure
def generate_sentences_with_structure(seed_text, texts, num_sentences=3):
    input_words = set()
    other_words = set()
    
    for sentence in texts:
        for word in sentence.split():
            if word.startswith(seed_text):
                input_words.add(word)
            else:
                other_words.add(word)
    
    input_words = list(input_words)
    other_words = list(other_words)
    
    if len(input_words) < 2 or len(other_words) < 1:
        return ["ಕ್ಷಮಿಸಿ, ಪೂರಕ ಮಾಹಿತಿಯ ಕೊರತೆ"]

    generated_sentences = []
    for _ in range(num_sentences):
        first_word, last_word = random.sample(input_words, 2)
        middle_word = random.choice(other_words)
        sentence = f"{first_word} {middle_word} {last_word}"
        generated_sentences.append(sentence)
    
    return generated_sentences

# Path to dataset
directory_path = r'datasets'
texts = load_texts_from_directory(directory_path)

def generate_audio(text, language='kn'):
    """Generate an audio file for the given text."""
    audio_file = f"static/audio/{uuid.uuid4().hex}.mp3"  # Generate a unique file name
    tts = gTTS(text=text, lang=language)
    tts.save(audio_file)  # Save the audio file
    return audio_file

def combine_audio(words, language='kn'):
    """Combine audio for all words in a row."""
    combined_audio = AudioSegment.silent(duration=500)  # Start with a short silence
    for word in words:
        audio_path = generate_audio(word, language)  # Generate audio for each word
        word_audio = AudioSegment.from_file(audio_path)
        combined_audio += word_audio + AudioSegment.silent(duration=500)  # Add silence between words
    combined_file = f"static/audio/{uuid.uuid4().hex}_row.mp3"  # Unique filename for the row
    combined_audio.export(combined_file, format="mp3")  # Save combined audio
    return combined_file


@app.route('/', methods=['GET', 'POST'])
def login():
    msg = ''
    if request.method == 'POST' and 'username' in request.form and 'password' in request.form:
        username = request.form['username']
        password = request.form['password']

        if username == "admin" and password == "admin":
            return render_template('home.html')
        else:
            msg = 'Incorrect username/password!'
    return render_template('login.html', msg=msg)

@app.route('/games')
def games():
    return render_template('games.html')

# Route for the game board page (gameboard.html)
@app.route('/gameboard')
def gameboard():
    return render_template('gameboard.html')


@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/index', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/senetence', methods=['GET'])
def senetence():
    return render_template('senetence.html')


@app.route('/english', methods=['GET'])
def english():
    return render_template('english_index.html')


@app.route('/englishsen', methods=['GET'])
def englishsen():
    return render_template('English_sentence.html')


@app.route('/process', methods=['GET', 'POST'])
def process():
    if request.method == 'POST':
        seed_text = request.form['seed_text']
        if len(seed_text) == 1:
            initial, middle, final = classify_words(seed_text, tokenizer, max_sequence_len)
            
            # Generate audio for each individual word
            audio_files = {
                "initial": [generate_audio(word) for word in initial],
                "middle": [generate_audio(word) for word in middle],
                "final": [generate_audio(word) for word in final],
            }

            generated_text = {
                "initial": initial,
                "middle": middle,
                "final": final,
                "audio_files": audio_files,
            }

            # Calculate maximum length of lists
            max_length = max(len(initial), len(middle), len(final))
        else:
            print("Callllllllllllllllllllllllllllling")
            generated_words = generate_text(seed_text, 10, model, max_sequence_len)
            generated_text = {"generated": generated_words, "audio_files": None}
            max_length = len(generated_words)

        return render_template('output1.html', generated_text=generated_text, seed_text=seed_text, max_length=max_length)





    

@app.route('/sentence', methods=['GET', 'POST'])
def sentence():
    if request.method == 'POST':
        seed_text = request.form['seed_text']

        results = [line.strip() for line in texts if line.startswith(seed_text) and len(line.split()) >= 3]

        # Shuffle results for random selection and limit to three
        if results:
            random.shuffle(results)  # Shuffle to randomize results
            generated_sentences = results[:3]
        else:
            generated_sentences = ["ಕ್ಷಮಿಸಿ, ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ"] 
        audio_files = [generate_audio(sentence) for sentence in generated_sentences]

        return render_template('output2.html', sentences=generated_sentences, audio_files=audio_files)


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))


@app.route('/process_en', methods=['POST'])
def process_en():
    seed_letter = request.form['seed_text'].lower()
    matching_words = [w for w in word_list if w.lower().startswith(seed_letter) and len(w) <= 10]

    if not matching_words:
        return render_template('output_3.html', words=["No matches"], audio_files=[""])

    selected_words = random.sample(matching_words, min(5, len(matching_words)))
    audio_files = [generate_audio(w, language='en') for w in selected_words]
    
    return render_template('output_3.html', words=selected_words, audio_files=audio_files)


def get_sentences_starting_with(letter, limit=10):
    # Get all sentences from corpus
    sentences = brown.sents()
    
    filtered_sentences = []
    
    for s in sentences:
        # Join words to make sentence
        sentence = ' '.join(s)
        
        # Check if sentence starts with given letter (case insensitive)
        if sentence.lower().startswith(letter.lower()):
            filtered_sentences.append(sentence)

    # If no sentence found
    if not filtered_sentences:
        return ["No matches"]

    # Return random samples
    return random.sample(filtered_sentences, min(limit, len(filtered_sentences)))


@app.route('/process_sen', methods=['POST'])
def process_sen():
    seed_letter = request.form['seed_text'].lower()

    # Get matching sentences
    selected_sentences = get_sentences_starting_with(seed_letter)

    # Generate audio files for each sentence
    audio_files = [generate_audio(sentence, language='en') for sentence in selected_sentences]

    return render_template('output_4.html', words=selected_sentences, audio_files=audio_files)



if __name__ == '__main__':
    app.run(debug=True)