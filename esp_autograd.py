from ulab import numpy as np # type: ignore

class Spyder:

    __array_priority__ = 1000

    def __init__(self, data: np.ndarray, parents = None):
        self.data = np.asarray(data, dtype=np.float)
        self.parents = parents if parents else []
        self._backward = lambda: None
        self.shape = () if not isinstance(self.data, np.ndarray) else self.data.shape
        self.ndim = 0 if not isinstance(self.data, np.ndarray) else self.data.ndim
        self.grad = 0.0 if self.ndim == 0 else np.zeros(self.shape)

    def _unbroadcast(self, grad, original_shape):

        if len(original_shape) == 0:
            return grad
        
        temp_grad = np.asarray(grad)
        
        while temp_grad.ndim < len(original_shape):
            temp_grad = temp_grad.reshape(
                (1,) + temp_grad.shape
            )

        while temp_grad.ndim > len(original_shape):
            temp_grad = np.sum(temp_grad, axis=0)

        for axis, size in enumerate(original_shape):
            if size == 1 and temp_grad.shape[axis] != 1:
                temp_grad = np.sum(
                    temp_grad,
                    axis=axis,
                    keepdims=True
                )
                
        return temp_grad.reshape(original_shape)

    def unstick(self):
        """return numpy array with no gradient tracking"""
        return self.data
    
    def _arachnify(self, other):
        """function to coerce other into a spyder"""
        if isinstance(other, Spyder):
            return other
        if isinstance(other, (int, float, np.ndarray)):
            return Spyder(other)
        raise TypeError(
                f"Received object of type {type(other)}, was unable to coerce to Spyder object"
                f"\nOnly supporting scalars, np.ndarrays and other spyders!"
                )

    def _outer(self, a, b):
        a = a.reshape((a.shape[0], 1))
        b = b.reshape((1, b.shape[0]))
        return np.dot(a, b)

    def _expand_dims(self, grad, axis):
        if axis == 0:
            return grad.reshape((1, self.shape[1]))
        elif axis == 1:
            return grad.reshape((self.shape[0], 1))
        return grad
    
    def __repr__(self):
        return f"Spyder(data = {self.data}, grad = {self.grad}, parents = {self.parents})"

    def __matmul__(self, other):
        """matric multiplication supporting only upto 2 dimensions"""
        other = self._arachnify(other)

        if self.ndim not in (1, 2) or other.ndim not in (1, 2):
            raise ValueError("Only supporting 1D and 2D matmul!\n"
                             f"Received arrays of dimensions {self.ndim}, {other.ndim}.")

        if self.shape[-1] != other.shape[0]:
            raise ValueError("Shape mismatch!"
                             f"Received arrays of shapes {self.shape}, {other.shape}")

        out = Spyder(np.dot(self.data, other.data), parents = [self, other])
        a, b = self.data, other.data

        def _backward():
            if self.ndim == 2 and other.ndim == 2:
                self.grad += np.dot(out.grad, b.T)
                other.grad += np.dot(a.T, out.grad)

            elif self.ndim == 1 and other.ndim == 1:
                self.grad += out.grad * b
                other.grad += out.grad * a

            elif self.ndim == 2 and other.ndim == 1:
                self.grad += self._outer(out.grad, b)
                other.grad += np.dot(a.T, out.grad)

            elif self.ndim == 1 and other.ndim == 2:
                self.grad += np.dot(out.grad, b.T)
                other.grad += self._outer(a, out.grad)

        out._backward = _backward
        return out
    
    def __pow__(self, other):
        assert (isinstance(other, (int, float))), "only supporting int/float powers for now"

        out = Spyder(self.data ** other, parents = [self]) 

        def _backward():
            self.grad += out.grad * other * (self.data ** (other - 1))

        out._backward = _backward
        return out

    def __add__(self, other):        
        other = self._arachnify(other)
        if other.ndim > 2 or self.ndim > 2:
            raise ValueError("Only supporting operations on "
                             "scalars, 1D vectors, or 2D matrices!\n"
                             f"Received arrays of dimensions: {self.ndim}, {other.ndim}")
        
        out = Spyder(self.data + other.data, parents=[self, other])

        def _backward():
            self.grad += self._unbroadcast(out.grad, self.shape)
            other.grad += other._unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __sub__(self, other):
        other = self._arachnify(other)
        out = Spyder(self.data - other.data, parents=[self, other])

        def _backward():
            self.grad += self._unbroadcast(out.grad, self.shape)
            other.grad += other._unbroadcast(-out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._arachnify(other)
        out = Spyder(self.data * other.data, parents=[self, other])
    
        def _backward():
            self.grad += self._unbroadcast(
                out.grad * other.data, self.shape
            )
            other.grad += other._unbroadcast(
                out.grad * self.data, other.shape
            )
        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = self._arachnify(other)

        return self * (other ** -1)

    def __neg__(self):
        out = Spyder(-self.data, parents = [self])
        def _backward():
            self.grad -= out.grad
        out._backward = _backward
        return out

    def __rsub__(self, other):
        return -self + other 

    def __radd__(self, other):
        return self + other # addition is commutative 

    def __rmul__(self, other):
        return self * other 

    def __rtruediv__(self, other):
        return other * (self ** -1) 

    def sum(self, axis = None, keepdims = False):
        out = Spyder(np.sum(self.data, axis = axis, keepdims=keepdims), parents = [self,])

        def _backward():
            if axis is None:    
                self.grad += np.ones(self.shape) * out.grad
                return
            grad = out.grad if (keepdims and axis is None) else self._expand_dims(out.grad, axis=axis)    
            self.grad += grad
                
        out._backward = _backward
        return out

    def mean(self, axis = None, keepdims = False):
        n = self.data.size if axis is None else np.size(self.data, axis = axis)
        return self.sum(axis = axis, keepdims = keepdims) / n

    def max(self, axis = None, keepdims = True):
        out_data = np.max(
            self.data,
            axis = axis,
            keepdims = keepdims
        )

        mask_data = out_data if (keepdims and axis is None) else self._expand_dims(out_data, axis)

        out = Spyder(out_data, parents = [self])

        def _backward():
            mask = (self.data == mask_data)
            counts = np.sum(mask, axis = axis, keepdims = True)

            if keepdims or axis is None:
                grad = out.grad
            else:
                grad = self._expand_dims(out.grad, axis = axis)

            self.grad = self.grad + mask * grad / counts

        out._backward = _backward
        return out


    def __getitem__(self, idx):
        out = Spyder(self.data[idx], parents = [self])

        def _backward():
            self.grad[idx] += out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Spyder(np.maximum(0, self.data), parents = [self])

        def _backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        x = self.data.flatten()
        result = np.empty(x.shape)

        for i in range(x.size):
            value = x[i]

            if value >= 0:
                result[i] = 1 / (1 + np.exp(-value))
            else:
                exp_x = np.exp(value)
                result[i] = exp_x / (1 + exp_x)

        out = Spyder(result.reshape(self.data.shape), parents = [self])

        def _backward():
            self.grad += out.grad * out.data * (1 - out.data)

        out._backward = _backward

        return out

    def log(self):
        x = np.maximum(self.data, 1e-8)
        out = Spyder(np.log(x), parents = [self]) # clip x value to make sure log doesnt go boom

        def _backward():
            mask = (self.data >= 1e-8)
            self.grad += mask * (1 / x) * out.grad 

        out._backward = _backward
        return out

    def exp(self):
        out_data = np.exp(self.data)
        out = Spyder(out_data, [self])

        def _backward():
            self.grad += out_data * out.grad 

        out._backward = _backward
        return out
    
    def retrace(self):

        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v.parents:
                    build_topo(parent)
                topo.append(v)
        build_topo(self)

        self.clean_webs()
        self.grad = 1.0 if self.ndim == 0 else np.ones(self.shape)
        for v in reversed(topo): 
            v._backward()

    def clean_webs(self):
        visited = set()

        def visit_parents(v):
            if v not in visited:
                visited.add(v)

                if v.ndim == 0:
                    v.grad = 0.0
                else:
                    v.grad[:] = 0

                for parent in v.parents:
                    visit_parents(parent)

        visit_parents(self)