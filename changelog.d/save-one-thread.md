### Saves are fast on machines with many processors

Before each save every trained tensor is searched for broken values. PyTorch did that with a thread for each processor it could see, also in a
container that may use only a few of them, and the save then waited on the system most of the time. The search takes one thread now, also when
an adapter is loaded. What is written is the same, byte for byte.
