import sys, os, re, yaml

class IncLoader(yaml.SafeLoader):
    pass

def _inc(loader, node):
    base = os.path.dirname(loader.name)
    with open(os.path.join(base, loader.construct_scalar(node))) as f:
        return yaml.load(f, IncLoader)
IncLoader.add_constructor('!include', _inc)

class QDumper(yaml.Dumper):
    pass
QDumper.add_representer(str, lambda d, x: d.represent_scalar('tag:yaml.org,2002:str', x, style='"'))

def dumped(root, suite):
    p = os.path.join(root, suite, 'environment.yaml')
    with open(p) as f:
        data = yaml.load(f, IncLoader)
    return yaml.dump(data, Dumper=QDumper, default_flow_style=False)

if __name__ == '__main__':
    root = sys.argv[1]
    for suite in sys.argv[2:]:
        t = dumped(root, suite)
        open(os.path.join(sys.argv[1], suite + '.dumped.yaml'), 'w').write(t)
        lines = t.split('\n')
        for i, l in enumerate(lines):
            for m in re.finditer(r'\{([a-z_0-9]+)\}', l):
                # find start of scalar: walk back to line with key
                j = i
                while j > 0 and not re.match(r'^\s*(- )?[\w\.\-/"]+:\s', lines[j]) and not re.match(r'^\s*- ', lines[j]):
                    j -= 1
                print(suite, m.group(1), 'L%d' % i, '| start:', lines[j][:90].strip(), '| here:', l.strip()[:120])
