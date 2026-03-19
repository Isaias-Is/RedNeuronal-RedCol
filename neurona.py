import numpy as np
from typing import List

class Neurona:
    def __init__(self, num_entradas: int, funcion_activacion: any, eta: int = .5, derivada_funcion_activacion: any = None):
        self.num_entradas = num_entradas
        self.pesos = np.random.random(num_entradas)
        self.sesgo = np.zeros(1)
        self.funcion_activacion = funcion_activacion # Referencia a la función de activación.
        self.derivada_funcion_activacion = derivada_funcion_activacion # Referencia a la derivada de la función de activación.
        self.eta = eta
        return

    def producto_punto(self, entradas): # Crear una copia de v(k), producto punto, o no? Aumentaría la memoria, pero reduciria el tiempo de procesamiento.
        pp = np.dot(entradas, self.pesos)
        print(f"- Producto punto: {pp}\n- Sesgo: {self.sesgo}\n- v(k)=pp={pp + self.sesgo}")
        return pp + self.sesgo

    def salida(self, entradas: List[np.int32]):
        """Función que usa la neurona sin entrenamiento, sólo usando sus propios pesos.

        Args:
            entradas (List[np.int32]): Lista de entradas.

        Returns:
            númerico: Salida desde la función de activación.
        """
        v = self.producto_punto(entradas)
        return self.funcion_activacion(v)

    def error(self, entradas, salida_deseada):
        return salida_deseada - self.salida(entradas) # Salida deseada - salida de la neurona.

    def entrenamiento_unicapa(self, entradas, salida_deseada):
        # Regla delta.
        self.pesos = self.pesos + self.eta * salida_deseada * self.error(entradas, salida_deseada) #w(k+1) = w(k) + eta * Y * 

    def entrenamiento_capa_oculta(self, entradas, salida_deseada = None, gradientes_pesos: List = None):
        error = None
        if salida_deseada is None: # Entrenamiento por retropropragación de capa de salida.
            gradiente = self.gradiente_capa_salida(entradas, gradientes_pesos)
        else: # Entrenamiento por retropropragación de capa de salida.
            error = self.error(entradas, salida_deseada)
            gradiente = self.gradiente_capa_salida(entradas, error)

        self.pesos = self.pesos + self.eta * gradiente * entradas # gradientes y entrada_anterior, tienen la misma longitud.
        return gradiente, error

    def gradiente_capa_salida(self, entradas, error):
        return error * self.derivada_funcion_activacion(self.producto_punto(entradas))

    def gradiente_capa_oculta(self, entradas, gradientes_pesos: List):
        return self.derivada_funcion_activacion(self.producto_punto(entradas)) * np.sum(gradientes_pesos)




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