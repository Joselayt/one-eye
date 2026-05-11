# importamos torch
import torch
import torch.nn as nn
import joblib

#importamos el framework
from flask import Flask, Response, request

# y otras librerias necesarias
import json
import random


#inicializamos el objeto flask
app = Flask(__name__)


#creamos el modelo de clasificacion de intencion del usuario
class clasificador(nn.Module):
    def __init__(self):
        super().__init__() #heredamos del constructor

        # creamos unos flags para luego modificarlas en el futuro
        self.personas, self.telefonos = None, None

        # importamos los vectores para vectorizar el texto de entrada
        self.vector = joblib.load('./model/vectorizer.pkl')
        self.encode = joblib.load('./model/Labels.pkl')

        # creamos la secuencia del modelo de classificacion
        self.fc1 = nn.Linear(54, 25)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(25, 10)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(10, 4)

        # importamos las respuestas establecidas por cada intencion
        with open('./DATA/Res.json', "r", encoding="utf-8") as j:
            self.res = json.load(j)


    #creamos el metodo del flujo
    def forward(self, x):

        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

    #aqui prcesaremos el resultado de la clase predicha del nuestro modelo
    def resultado(self, x):

        x = torch.argmax(x, dim=1)
        x = self.encode.inverse_transform(x)[0]
        print(x)
        return x

    # dependiendo de la clase que recibe como parametro, construimos una respuesta a base de reglas
    def generar_respuesta(self, x):
        
        if x == "personas":
            if self.personas > 1:
                return random.choice(self.res['personas_plural']).format(personas=self.personas)
            else:
                return random.choice(self.res['personas_singular'])

        elif x == "telefonos":
            if self.telefonos > 1:
                return random.choice(self.res['telefonos_plural']).format(personas=self.telefonos)
            else:
                return random.choice(self.res['telefonos_singular'])


        elif x == "ambos":
            return random.choice(self.res['ambos']).format(personas=self.personas, telefonos=self.telefonos)
            

        else:
            return random.choice(self.res['ninguno'])

    # este es el metodo principal donde el modelo recibe el texto como string y lo procesa devolviendo la respuesta final
    def process_text(self, x):
        text, self.personas, self.telefonos = x
        x = self.vector.transform([text]).toarray()
        x = torch.tensor(x, dtype=torch.float32)
        x = self(x)
        x = self.resultado(x)
        x = self.generar_respuesta(x)
        return x

# inicilizamos la arquitectura del modelo
model = clasificador()

#cargamos los pesos
model.load_state_dict(torch.load('./model/clasificador.pt'))


# creamos nuestro unico endpoint
@app.route('/', methods=['POST', 'GET'])
def index():

    if request.method == "POST":
        X = request.args
        X = model.process_text(X)

    return X

# corremos nuestro servicio
app.run(host="0.0.0.0")