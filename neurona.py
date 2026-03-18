import numpy as np
from typing import List

class Neurona:
    def __init__(self, num_entradas: int, funcion_activacion: any):
        self.num_entradas = num_entradas
        self.pesos = np.random.random(num_entradas)
        self.sesgo = np.zeros(1)
        self.funcion_activacion = funcion_activacion # Referencia a la función de activación.
        return

    def producto_punto(self, entradas):
        pp = np.dot(entradas, self.pesos)
        print(f"- Producto punto: {pp}\n- Sesgo: {self.sesgo}\n- v(k)=pp={pp + self.sesgo}")
        return pp + self.sesgo

    def salida(self, entradas: List[np.int32]):
        pp = self.producto_punto(entradas)
        return self.funcion_activacion(pp)

def signo(val: int) -> np.int8:
    return np.int8(1 if val >= 0 else -1)

#print(type(signo(-1)))
#print(signo(-124))
#print(signo(-12.4))
#print(type(signo(1)))
#print(type(signo(14.3)))
#print(signo(-1.e3))

n = Neurona(2, signo)
print(n.salida(np.int32([1, 1])))