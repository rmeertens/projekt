# Listing of the public Argoverse 2 bucket (S3 ListObjects over HTTPS).
import urllib.request, re, sys
B='https://argoverse.s3.amazonaws.com/'
def ls(prefix, delim=True):
    out=[]; marker=''
    while True:
        u=f'{B}?prefix={prefix}' + ('&delimiter=/' if delim else '') + (f'&marker={marker}' if marker else '')
        t=urllib.request.urlopen(u).read().decode()
        keys=re.findall(r'<Key>([^<]*)</Key>',t); pre=re.findall(r'<Prefix>([^<]*)</Prefix>',t)[1:]
        out+= pre if delim else keys
        if '<IsTruncated>true' not in t: return out
        marker = re.findall(r'<NextMarker>([^<]*)</NextMarker>',t)[0] if delim else keys[-1]
if __name__=='__main__':  # list the logs of a split: av2_list.py val
    for p in ls(f'datasets/av2/sensor/{sys.argv[1] if len(sys.argv) > 1 else "val"}/'): print(p.split('/')[-2])
