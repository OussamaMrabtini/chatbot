import os 
import json
import random
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return F.softmax(x, dim=1)
    
class ChatbotAssistant:
    def __init__(self, intense_path, function_mapping = None):
        self.model = None
        self.intents_path = intense_path

        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        self.function_mapping = function_mapping

        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):
        tokens = nltk.word_tokenize(text)
        lemmatizer = nltk.WordNetLemmatizer()
        return [lemmatizer.lemmatize(token.lower()) for token in tokens]
    
    def bag_of_words(self, tokenized_sentence):
        return [1 if word in tokenized_sentence else 0 for word in self.vocabulary]
    
    def parse_intents(self):
        lemmematizer = nltk.WordNetLemmatizer()

        if os.path.exists(self.intents_path):
            with open(self.intents_path, 'r') as file:
                data = json.load(file)

            for intent in data['intents']:
                for pattern in intent['patterns']:
                    tokens = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(tokens)
                    self.documents.append((tokens, intent['tag']))
                
                if intent['tag'] not in self.intents:
                    self.intents.append(intent['tag'])
                    self.intents_responses[intent['tag']] = intent['responses']

            self.vocabulary = sorted(set(self.vocabulary))
            self.intents = sorted(set(self.intents))

    def prepare_dataset(self):
        bags = []
        indices = []

        for doc in self.documents:
            words = doc[0]
            bag = self.bag_of_words(words)

            intent_index = self.intents.index(doc[1])

            bags.append(bag)
            indices.append(intent_index)    

        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, epochs, batch_size, learning_rate):
        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(input_size=self.X.shape[1], output_size=len(self.intents))
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            running_loss = 0.0

            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(dataloader):.4f}')

    def save_model(self, model_path, dimentions_path):
        torch.save(self.model.state_dict(), model_path)

        with open(dimentions_path, 'w') as file:
            json.dump({
                'input_size': self.X.shape[1],
                'output_size': len(self.intents),
            }, file)
    def load_model(self, model_path, dimentions_path):
        with open(dimentions_path, 'r') as file:
            dimensions = json.load(file)

        self.model = ChatbotModel(input_size=dimensions['input_size'], output_size=dimensions['output_size'])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

    def process_input(self, user_input):
        tokenized_input = self.tokenize_and_lemmatize(user_input)
        bag = self.bag_of_words(tokenized_input)
        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            prediction = self.model(bag_tensor)

        predicted_class_index = torch.argmax(prediction, dim=1).item()
        predicted_intent = self.intents[predicted_class_index]

        function_result = ""
        if self.function_mapping:
            if predicted_intent in self.function_mapping:
                function_result = self.function_mapping[predicted_intent]()

        if self.intents_responses[predicted_intent]:
            response = random.choice(self.intents_responses[predicted_intent])
            if function_result:
                response += " " + function_result
            return response
        else:
            return "Sorry, I don't have a response for that."
        

def get_stocks():
    stocks = ["AAPL", "GOOGL", "AMZN", "MSFT", "TSLA"]
    selected_stocks = random.sample(stocks, 3)
    return ", ".join(selected_stocks)

if __name__ == "__main__":
    function_mapping = {
        "stocks": get_stocks
    }

    # assistant = ChatbotAssistant(intense_path='intents.json', function_mapping=function_mapping)
    # assistant.parse_intents()
    # assistant.prepare_dataset()
    # assistant.train_model(epochs=100, batch_size=8, learning_rate=0.001)
    # assistant.save_model('chatbot_model.pth', 'model_dimensions.json')
    assistant = ChatbotAssistant(intense_path='intents.json', function_mapping=function_mapping)
    assistant.parse_intents()
    assistant.load_model('chatbot_model.pth', 'model_dimensions.json')

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                break
            response = assistant.process_input(user_input)
            print(f"Chatbot: {response}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")