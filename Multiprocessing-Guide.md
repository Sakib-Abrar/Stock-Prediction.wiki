You can not run your python code on a GPU unless you are using a library that is implemented to use parallel processing. Or you have to implement the parallel processing yourself. Running your recursive functions on GPU won't make it faster.<br>

To make sure CUDA drivers are installed properly use this command in any OS:
```
nvcc --version
```

Do not use 
```
nvidia-smi
```
 command as it shows CUDA version even if it's not properly installed. It only works for older CUDA versions.<br>

### Pytorch:<br>
In pytorch you have to specifically select the GPU using below code:
```
if torch.cuda.is_available():
  dev = "cuda:0" 
else:  
  dev = "cpu"
```

### Tensorflow:<br>
Latest version of tensorflow automatically uses GPUs if it's available. To make sure tensorflow is using the GPU add this code in your code or notebook:
```
import tensorflow as tf
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
```

### Running code on CPU only:
If you do not want to use the GPU you can use this code:<br>
```
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
```

You can also run the python script using below command to hide the GPU from the script:
```
export CUDA_VISIBLE_DEVICES=-1
```

You can re-enable GPU in the shell by running:
```
export CUDA_VISIBLE_DEVICES=0
```

Note: By default you GPU number should be 0. If you have multiple GPUs or due to other reasons GPU ID can be different.

### Sharing GPU:
It is possible to share a single GPU between multiple scripts or notebooks by default. But tensorflow or pytorch may allocate the whole GPU memory for a single notebook preventing others from using the GPU. If you really need to share a single GPU (avoid if possible as performance will take a hit), you can limit memory allocation so that others may share the GPU:
```
gpu_num = 0
tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[gpu_num], True)
```

For pytorch the code looks like this:
```
# fraction must be a float between 0 and 1
fraction = .5
if device is None:
    device = torch.cuda.current_device()
device = _get_device_index(device)
torch._C._cuda_setMemoryFraction(fraction, device)
```
Note: Running a code as a python script (.py) is always faster and takes a bit less memory than running code as notebook (.ipynb) files.

## Sharing CPU:
If you run your code as separate scripts, by default you code should be running on multiple CPUs. In case you are using Jupyter or VSCode to run your notebook, you may notice that some CPUs are not being used. Please again note that if your code is heavily serialized, python will run the code on a single CPU. So if possible write your code in a way so that it can be converted into multiple scripts and run in multiple terminals. You can use below code to parallelize the process but running in multiple terminals or shells is better.

```
import multiprocessing
import os                                                               
 
# Creating the tuple of all the processes
all_processes = ('script_A.py', 'script_B.py', 'script_C.py', 'script_D.py')                                    
                                                  
# This block of code enables us to call the script from command line.                                                                                
def execute(process):                                                             
    os.system(f'python {process}')                                       
                                                                                
                                                                                
process_pool = multiprocessing.Pool(processes = 4)                                                        
process_pool.map(execute, all_processes)
```