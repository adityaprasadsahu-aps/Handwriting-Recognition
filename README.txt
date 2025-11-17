It contains two python files
break_docs.py helps to break the docs into several image samples saved in `dataset2`

You may also use `CVL_dataset` instead of `dataset2`.
Use the images in `CVL_dataset2` (Example given in the folder)
Structure must be like:
 CVL_dataset2
 ├── writer_001
 │   ├── 0001-1-0.jpg
 │   ├── 0001-1-2.jpg
 │   └── ...
 ├── writer_002
 │   ├── 0002-1-0.jpg
 │   ├── 0002-1-1.jpg
 │   └── ...

You are free to choose writers in `CVL_dataset`, 0001 means writer_001 and 0002 means writer_002; similarly for others these conditions are the same

Change `CVL_TRAIN_PATH` in order to use any of the `CVL_dataset` or `dataset2`. 
The code by default has CVL_TRAIN_PATH="CVL_Dataset2"

Please refer other two documents for more info.
The team is currently working to deploy the model.

So you may extract it and use directly.
