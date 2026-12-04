from pathlib import Path
import zipfile, shutil, os

def unpack_named(archive,target,required):
    archive=Path(archive);target=Path(target);target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        for name in required:
            if names.count(name)!=1:raise ValueError(f'Archive requires exactly one {name}')
            dst=target/name;tmp=dst.with_suffix(dst.suffix+'.tmp');dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as a,open(tmp,'wb') as b:shutil.copyfileobj(a,b)
            os.replace(tmp,dst)
    return target

def pack_named(archive,folder,names):
    archive=Path(archive);folder=Path(folder);archive.parent.mkdir(parents=True,exist_ok=True)
    tmp=archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(folder/name,name)
    os.replace(tmp,archive);return archive

def find_input(name,root,work):
    options=[Path.cwd()/name,Path(root)/name,Path(root)/'data'/name,Path(work)/name,Path('/content')/name,Path('/kaggle/working')/name]
    return next((p for p in options if p.is_file()),None)
