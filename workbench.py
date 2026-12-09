"""Equal-budget MNIST experiments, a locked test, and an inspectable error gallery."""
import argparse
import base64
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from reporting import write_report

ROOT=Path(__file__).resolve().parent
SEED=42
CONFIGS=[("Baseline 128",(128,),"Adam"),("Wider 256",(256,),"Adam"),
         ("Deeper 128 + 64",(128,64),"Adam"),("SGD 128",(128,),"SGD")]

def confidence_policy(probabilities, labels, target_error=.01):
    confidence=probabilities.max(axis=1)
    errors=probabilities.argmax(axis=1)!=labels
    options=[]
    for threshold in [.5,.6,.7,.8,.85,.9,.95,.97,.99,1.0]:
        accepted=confidence>=threshold
        if accepted.any() and errors[accepted].mean()<=target_error:
            options.append((int(accepted.sum()),threshold))
    return max(options)[1] if options else 1.01

def policy_metrics(probabilities, labels, threshold):
    accepted=probabilities.max(axis=1)>=threshold
    wrong=probabilities.argmax(axis=1)!=labels
    return {"total":len(labels),"accepted":int(accepted.sum()),
            "coverage_pct":round(float(accepted.mean()*100),3),
            "accepted_error_pct":round(float(wrong[accepted].mean()*100),3) if accepted.any() else None,
            "accuracy_pct":round(float((~wrong).mean()*100),3)}

def thumbnail(image):
    from PIL import Image
    stream=BytesIO()
    Image.fromarray(np.uint8(np.clip(image,0,1)*255)).save(stream,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode()

def case_report(name,images,labels,probabilities,threshold):
    prediction=probabilities.argmax(axis=1)
    confidence=probabilities.max(axis=1)
    wrong=np.flatnonzero(prediction!=labels)
    indices=wrong[np.argsort(confidence[wrong])[::-1]][:36]
    return {"name":name,**policy_metrics(probabilities,labels,threshold),
            "confusion_matrix":confusion_matrix(labels,prediction,labels=np.arange(10)).tolist(),
            "mistakes":[{"index":int(i),"actual":int(labels[i]),"predicted":int(prediction[i]),
                         "confidence":round(float(confidence[i]),5),"thumbnail":thumbnail(images[i])} for i in indices]}

def run(epochs=10,batch_size=128):
    if epochs<1 or batch_size<1:raise ValueError("Epochs and batch size must be positive.")
    import tensorflow as tf
    from scipy.ndimage import gaussian_filter, rotate
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    (images,labels),(test_images,test_labels)=tf.keras.datasets.mnist.load_data()
    train,validation=train_test_split(np.arange(len(labels)),test_size=.2,random_state=SEED,stratify=labels)
    selection,calibration=train_test_split(validation,test_size=.5,random_state=43,stratify=labels[validation])
    images=images.astype("float32")/255
    test_images=test_images.astype("float32")/255
    out=ROOT/"workbench_artifacts";out.mkdir(exist_ok=True)
    records=[];models={}
    def dataset(x,y=None,training=False):
        d=tf.data.Dataset.from_tensor_slices(x if y is None else (x,y))
        if training:d=d.shuffle(4096,seed=SEED)
        options=tf.data.Options();options.threading.private_threadpool_size=1
        options.threading.max_intra_op_parallelism=1
        return d.batch(batch_size).prefetch(1).with_options(options)
    def predict(model,x):
        return model.predict(dataset(x),verbose=0)
    for name,nodes,optimizer in CONFIGS:
        tf.keras.utils.set_random_seed(SEED)
        model=tf.keras.Sequential([tf.keras.layers.Input((28,28)),tf.keras.layers.Flatten()]+
              [tf.keras.layers.Dense(n,activation="relu") for n in nodes]+
              [tf.keras.layers.Dense(10,activation="softmax")])
        opt=tf.keras.optimizers.Adam(.001) if optimizer=="Adam" else tf.keras.optimizers.SGD(.01,momentum=.9)
        model.compile(optimizer=opt,loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        start=time.perf_counter()
        history=model.fit(dataset(images[train],labels[train],True),epochs=epochs,
                          validation_data=dataset(images[selection],labels[selection]),verbose=2)
        record={"name":name,"hidden_layers":list(nodes),"optimizer":optimizer,"epochs":epochs,"batch_size":batch_size,
                "selection_accuracy_pct":round(history.history["val_accuracy"][-1]*100,3),
                "selection_loss":float(history.history["val_loss"][-1]),
                "training_seconds":round(time.perf_counter()-start,3),"parameters":model.count_params(),
                "history":{k:[float(x) for x in v] for k,v in history.history.items()}}
        records.append(record);models[name]=model
        print("Completed",name,flush=True)
    # Lock the chosen family before calibration or test labels are consulted.
    chosen=max(records,key=lambda r:(r["selection_accuracy_pct"],-r["selection_loss"]))["name"]
    model=models[chosen]
    calibration_p=predict(model,images[calibration])
    threshold=confidence_policy(calibration_p,labels[calibration])
    cases=[]
    for record in records:
        p=predict(models[record["name"]],test_images)
        record["test_accuracy_pct"]=round(float((p.argmax(axis=1)==test_labels).mean()*100),3)
        if record["name"]==chosen:
            cases.append(case_report("Clean test",test_images,test_labels,p,threshold))
    stress=[("Rotation +12 degrees",rotate(test_images,12,axes=(1,2),reshape=False,order=1,mode="constant",cval=0)),
            ("Gaussian blur sigma 0.8",gaussian_filter(test_images,sigma=(0,.8,.8))),
            ("Contrast 35%",test_images*.35)]
    for name,transformed in stress:
        cases.append(case_report(name,transformed,test_labels,predict(model,transformed),threshold))
    model.save(out/"selected.keras")
    model_hash=hashlib.sha256((out/"selected.keras").read_bytes()).hexdigest()
    source=Path(os.environ.get("KERAS_HOME",str(Path.home()/".keras")))/"datasets/mnist.npz"
    result={"protocol_version":1,"seed":SEED,"source":"Keras MNIST, 60,000 training and 10,000 test images",
            "source_url":"https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
            "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"selected_model_sha256":model_hash,
            "split":{"training":len(train),"selection":len(selection),"calibration":len(calibration),"test":len(test_labels)},
            "split_hashes":{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in [("training",train),("selection",selection),("calibration",calibration)]},
            "selected":chosen,"threshold":threshold,"calibration_target_error_pct":1,
            "calibration":policy_metrics(calibration_p,labels[calibration],threshold),"experiments":records,"cases":cases,
            "runtime":{"python":platform.python_version(),"tensorflow":tf.__version__,"keras":tf.keras.__version__,"numpy":np.__version__},
            "limits":["Equal epochs and batches, not equal compute or parameter counts.",
                      "The confidence policy is selected on a separate calibration set; future error is not guaranteed.",
                      "Stress cases change image quality while retaining the original digit labels.",
                      "These are digit benchmarks, not measured performance on work forms or equipment records."]}
    (out/"evidence.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    build_report(result)
    print("Selected:",chosen,"Threshold:",threshold,"Clean accuracy:",cases[0]["accuracy_pct"],flush=True)
    return result

def build_report(result):
    body="""<div class="notice">The selected model is locked using selection accuracy. Confidence policy uses a separate calibration block. Test and stress results do not change that selection.</div>
    <section class="panel"><h2>Same budget. Different mistakes.</h2><p>Every model receives the same epochs, batches and split. Training time and parameter counts make the compute difference visible.</p><div id="experiments"></div></section>
    <section class="panel"><h2>When should the model request review?</h2><div id="policies"></div><p class="muted">Coverage is the share accepted automatically. Accepted error counts mistakes among accepted examples. Softmax confidence is not a guarantee.</p></section>
    <section class="panel"><h2>Confident mistakes, up close</h2><div class="toolbar"><label>Input condition <select id="condition"></select></label><label>Actual digit <select id="digit"><option value="">All digits</option></select></label></div><p id="gallery-note" class="muted"></p><div id="gallery" class="gallery"></div></section>
    <section class="panel"><h2>Where do the digits get confused?</h2><p>Rows are actual labels; columns are predictions for the selected input condition.</p><div id="confusion"></div></section>
    <section class="panel"><h2>Reproduce the result</h2><div id="provenance"></div><details><summary>Limits and assumptions</summary><ul id="limits"></ul></details></section>"""
    script="""
    cards([['Selected model',D.selected,'Selection accuracy, then loss'],['Clean test',N(D.cases[0].accuracy_pct)+'%','10,000 untouched test images'],['Policy threshold',N(D.threshold,3),'Chosen from 6,000 calibration images'],['Training budget',D.experiments[0].epochs+' epochs','Same for all four models']]);
    table('experiments',['Model','Selection accuracy','Test accuracy','Parameters','Seconds'],D.experiments.map(r=>[r.name+(r.name===D.selected?' · selected':''),N(r.selection_accuracy_pct)+'%',N(r.test_accuracy_pct)+'%',N(r.parameters,0),N(r.training_seconds)]));
    table('policies',['Condition','Accuracy','Auto-accepted','Accepted error'],D.cases.map(r=>[r.name,N(r.accuracy_pct)+'%',N(r.coverage_pct)+'%',r.accepted_error_pct==null?'No accepted images':N(r.accepted_error_pct)+'%']));
    document.getElementById('condition').innerHTML=D.cases.map((c,i)=>'<option value="'+i+'">'+E(c.name)+'</option>').join('');
    document.getElementById('digit').innerHTML+=Array.from({length:10},(_,i)=>'<option>'+i+'</option>').join('');
    function gallery(){const c=D.cases[Number(document.getElementById('condition').value)];const f=document.getElementById('digit').value;const rows=c.mistakes.filter(r=>f===''||r.actual===Number(f));document.getElementById('gallery-note').textContent='Up to 36 most confident errors in this condition; '+rows.length+' match this filter. These are selected failures, not a random sample.';
    document.getElementById('gallery').innerHTML=rows.map(r=>'<article class="digit"><img alt="Test digit '+r.actual+' misclassified as '+r.predicted+'" src="'+r.thumbnail+'"><strong>Actual '+r.actual+' → '+r.predicted+'</strong><span>'+N(r.confidence*100)+'% confidence</span><br><span>Test index '+r.index+'</span></article>').join('')||'<p>No matching errors in the saved gallery.</p>';
    table('confusion',['Actual / predicted',0,1,2,3,4,5,6,7,8,9],c.confusion_matrix.map((r,i)=>[i,...r]));}
    document.getElementById('condition').addEventListener('change',gallery);document.getElementById('digit').addEventListener('change',gallery);gallery();
    table('provenance',['Item','Recorded value'],[['Training / selection / calibration / test',Object.values(D.split).join(' / ')],['Source SHA-256',D.source_sha256],['Selected checkpoint SHA-256',D.selected_model_sha256],['Runtime',JSON.stringify(D.runtime)]]);
    document.getElementById('limits').innerHTML=D.limits.map(x=>'<li>'+E(x)+'</li>').join('');
    """
    write_report(ROOT/"workbench.html","When a digit needs a second look",
                 "An equal-budget MNIST comparison with confidence, rejection coverage and visible mistakes.",result,body,script)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--epochs",type=int,default=10);parser.add_argument("--batch-size",type=int,default=128)
    args=parser.parse_args();run(args.epochs,args.batch_size)
