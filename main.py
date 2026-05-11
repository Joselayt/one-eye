#VISION MODULES
import cv2
from ultralytics import YOLO
import torch


#AUDIO MODULES
import sounddevice as sd
import whisper
import pyttsx3

#OTHER MODULES
import threading
import time
import keyboard
import numpy as np
import requests

"""
el proyecto tiene dos carpetas: DATA Y model.
En DATA es donde se encuentra el diccionario de respuestas predefinidas de nuestro modelo
En model se encuntran los pesos de: el modelo de vision (yolov8n.pt), el mdoelo de clasisficacion (clasificacion.pt)
tambien se encuentran el vector y el codificador de clases: (vectorizer.pkl, Labels.pkl)

"""





# establecemos una regla estricta que no permita a open cv ni torch abrir mas de un hilo
torch.set_num_threads(1)
cv2.setNumThreads(1)

# creamos un flag y una lista donde pondremos el audio crudo
signal, audio = False, []



#creamos la clase Vision, nuestra clase principal
class Vision():

    def __init__(self):

        # establecemos todos las variebles de nuestra clase
        self.results = {'personas':0, 'telefonos':0}
        self.cap = None
        self.T = threading.Event()
        self.frame = None
        self.Y = YOLO('./model/yolov8n.pt')
        self.W = whisper.load_model('base')
        self.P = pyttsx3.init()

        # buscamos si tenemos una voz en español en nuestro sistema (la voz que respondera al usuario), si no seguimos por la predeterminada
        for V in self.P.getProperty('voices'):
            if "spanish" in V.name or "español" in V.name:
                self.P.setProperty('voice', V.id)
                print("Voz española selecionada")
        
        # levantamos procesos paralelos, uno que procesa el video y otro que escucha lo que dice el usuario
        threading.Thread(target=lambda:self.processing(), daemon=True).start()
        threading.Thread(target=lambda:self.speech_text(), daemon=True).start()

        #inicializamos nuestro bucle principal
        self.loop_vision()  


    # aqui corre la vision de nuestro modelo
    def loop_vision(self):


        if self.cap is None:
            # usamos la camara principal de la maquina como vision
            self.cap = cv2.VideoCapture(0)

            while not self.T.is_set():
                ret, frame = self.cap.read()
                if not ret:
                    self.cap = None
                    break
                self.frame = frame

                #mostramos la imagen en una ventana
                cv2.imshow('Baston Parlanchin', frame)

                #la actualizamos cada 1 milisegundo, si pulsamos el boton q el programa se cierra
                if cv2.waitKey(1) &0xFF ==ord('q'):
                    self.close_cap()


    #a qui procesamos nuestros datos
    def processing(self):
        person = 0
        cell = 0

        # nuestro modelo solo busca si hay personas o telefonos
        while not self.T.is_set():
            if self.frame is not None:
                result = self.Y(self.frame, verbose=False)
                for r in result:
                    for box in r.boxes:
                        cls = box.cls.item()
                        if "person" in r.names[cls]:
                            person +=1
                        if "cell" in r.names[cls]:
                            cell +=1
                    #si existen alguno de llos dos o ambos, los guarda
                    self.results['personas'] = person
                    self.results['telefonos'] = cell

                    person = 0
                    cell = 0
    
    # el metodo que convierte el audio del usuario en texto a procesar
    def speech_text(self):
        global audio, signal

        # escuchamos en un canal en una frecuencia de 16000 MH
        with sd.InputStream(samplerate=16000, channels=1, callback=self.callback):

            
            while not self.T.is_set():
                # nuestro modelo solo escucha cuando pulsamos el boton de 'space' = 'barra de espacio'
                if keyboard.is_pressed('space'):
                    signal = True
                else:
                    signal = False
                    print("no grabando", end="\r")
                    if audio != []:
                        A = np.vstack(audio).flatten()
                        
                        #self.W.transcribe(A)

                        text = "hay personas en la sala?"

                        # enviamos el texto del usuario a nuestra api y esperamos la respuesta y no hay respuesta valida, el modelo ignora lo que dijo el usuario
                        res = requests.post('http://localhost:5000', params={'text':text, 'personas':self.results['personas'], 'telefonos':self.results['telefonos']})
                        if res.status_code == 200:
                            respuesta = res.text
                        else:
                            continue
                        
                        # la respuesta se carga al metodo que convierte el texto en audio
                        self.responder(respuesta)
                        audio = []

    # este es el metodo que convierte texto a audio
    def responder(self, x):

        # usar playsound en produccion
        print(x)
        self.P.say(x)
        time.sleep(5)
        self.P.runAndWait()
        self.P.stop()
        print("fin")



    def callback(self, indata, frames, time, status):
        global signal, audio

        if signal:
            print("si grabando", end="\r")
            audio.append(indata.copy())

    # el metodo eque llamamos cuando vamos a cerrar el sistema
    def close_cap(self):
        if self.cap is not None:
            self.T.set()
            self.cap.release()
            self.cap = None
            cv2.destroyAllWindows()

    # el metodo eque define como se llama nuestro sistema
    def __str__(self):
        return 'Baston_Parlanchin.. Object()'

    def __len__(self):
        return len(self.results)




# inicializamos nuestro sistema de Vision
m = Vision()

