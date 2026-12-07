"""Typed static Inventor/VRML ASCII syntax, without graphics or resource IO."""
import re

_NUMBER=r'[+-]?(?:0[xX][0-9a-fA-F]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
_TOKEN=re.compile(r'(?P<space>\s+|,)|(?P<comment>\#[^\r\n]*)|(?P<string>"(?:[^"\\]|\\[\s\S])*")|(?P<number>'+_NUMBER+r')|(?P<name>[^\s\x00-\x20"#{}\[\],.\\+\-0-9][^\s\x00-\x20"#{}\[\],.\\]*)|(?P<mark>[{}\[\]])')

_VRML={
 'Group':dict(children='MN',bboxCenter='V3',bboxSize='V3'),
 'Transform':dict(children='MN',bboxCenter='V3',bboxSize='V3',translation='V3',rotation='V4',scale='V3',scaleOrientation='V4',center='V3'),
 'Shape':dict(appearance='N',geometry='N'),
 'Appearance':dict(material='N',texture='N',textureTransform='N'),
 'Material':dict(ambientIntensity='F',diffuseColor='V3',emissiveColor='V3',shininess='F',specularColor='V3',transparency='F'),
 'Coordinate':dict(point='M3'), 'Normal':dict(vector='M3'), 'Color':dict(color='M3'),
 'TextureCoordinate':dict(point='M2'),
 'IndexedFaceSet':dict(coord='N',coordIndex='MI',color='N',colorIndex='MI',colorPerVertex='B',normal='N',normalIndex='MI',normalPerVertex='B',texCoord='N',texCoordIndex='MI',ccw='B',solid='B',convex='B',creaseAngle='F'),
 'ImageTexture':dict(url='MS',repeatS='B',repeatT='B'),
 'TextureTransform':dict(translation='V2',rotation='F',scale='V2',center='V2'),
 'WorldInfo':dict(title='S',info='MS'),
 'Switch':dict(choice='MN',whichChoice='I',bboxCenter='V3',bboxSize='V3'),
}
_IV={
 'Separator':dict(renderCaching='E',boundingBoxCaching='E',renderCulling='E',pickCulling='E'),
 'Group':{}, 'TransformSeparator':{},
 'Translation':dict(translation='V3'), 'Rotation':dict(rotation='V4'), 'Scale':dict(scaleFactor='V3'),
 'Transform':dict(translation='V3',rotation='V4',scaleFactor='V3',scaleOrientation='V4',center='V3'),
 'MatrixTransform':dict(matrix='V16'), 'Units':dict(units='E'),
 'Coordinate3':dict(point='M3'), 'Normal':dict(vector='M3'), 'TextureCoordinate2':dict(point='M2'),
 'Material':dict(ambientColor='M3',diffuseColor='M3',emissiveColor='M3',specularColor='M3',shininess='MF',transparency='MF'),
 'BaseColor':dict(rgb='M3'), 'MaterialBinding':dict(value='E'), 'NormalBinding':dict(value='E'),
 'TextureCoordinateBinding':dict(value='E'),
 'ShapeHints':dict(vertexOrdering='E',shapeType='E',faceType='E',creaseAngle='F'),
 'IndexedFaceSet':dict(coordIndex='MI',materialIndex='MI',normalIndex='MI',textureCoordIndex='MI'),
 'FaceSet':dict(numVertices='MI',startIndex='I'),
 'Info':dict(string='S'), 'Label':dict(label='S'), 'LightModel':dict(model='E'),
 'Texture2':dict(filename='S',wrapS='E',wrapT='E',model='E',blendColor='V3'),
 'Texture2Transform':dict(translation='V2',rotation='F',scaleFactor='V2',center='V2'),
}


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('外部几何读取已取消。')


class _Parser:
    def __init__(self,text,fmt,cancel):
        self.text,self.fmt,self.cancel=text,fmt,cancel
        self.tokens=[];position=0
        while position<len(text):
            if len(self.tokens)%1024==0:_check(cancel)
            match=_TOKEN.match(text,position)
            if match is None:self.fail('无法识别的字符。',position)
            kind=match.lastgroup
            if kind not in ('space','comment'):self.tokens.append((kind,match[0],position))
            position=match.end()
        self.at=0;self.definitions={};self.schema=_VRML if fmt=='VRML2' else _IV

    def fail(self,message,position=None):
        if position is None:position=self.tokens[self.at][2] if self.at<len(self.tokens) else len(self.text)
        raise ValueError(f'外部几何第{self.text.count(chr(10),0,position)+1}行：{message}')

    def peek(self,value=None):
        return self.at<len(self.tokens) and (value is None or self.tokens[self.at][1]==value)

    def pop(self,kind=None):
        if not self.peek():self.fail('文件意外结束。')
        token=self.tokens[self.at]
        if kind is not None and token[0]!=kind:self.fail('字段值类型不符。')
        self.at+=1
        if self.at%1024==0:_check(self.cancel)
        return token[1]

    def expect(self,value):
        if not self.peek(value):self.fail('需要 '+value)
        self.pop()

    def number(self,integer=False):
        raw=self.pop('number')
        if 'x' in raw.lower():value=int(raw,16)
        elif any(char in raw for char in '.eE'):
            if integer:self.fail('整数字段不能使用浮点数。')
            value=float(raw)
        else:value=int(raw,10)
        return value

    def scalar(self,typ):
        if typ=='I':return self.number(True)
        if typ=='F':return self.number()
        if typ=='S':
            return self.pop('string')[1:-1].replace('\\"','"').replace('\\\\','\\')
        if typ=='B':
            value=self.pop('name')
            if value not in ('TRUE','FALSE'):self.fail('布尔值需要TRUE或FALSE。')
            return value=='TRUE'
        if typ=='E':return self.pop('name')
        if typ=='N':return self.node()
        if typ.startswith('V'):return [self.number() for _ in range(int(typ[1:]))]
        self.fail('未知字段类型。')

    def field(self,typ):
        if not typ.startswith('M'):return self.scalar(typ)
        subtype=typ[1:];subtype='V'+subtype if subtype.isdigit() else subtype
        values=[]
        if self.peek('['):
            self.pop()
            while not self.peek(']'):
                value=self.scalar(subtype)
                if subtype.startswith('V'):values.extend(value)
                else:values.append(value)
            self.pop()
        else:
            value=self.scalar(subtype);values=value if subtype.startswith('V') else [value]
        return values

    def node(self):
        _check(self.cancel)
        if self.peek('NULL'):self.pop();return None
        if self.peek('USE'):
            self.pop();name=self.pop('name')
            if name not in self.definitions:self.fail('USE引用未定义节点：'+name)
            return self.definitions[name]
        name=None
        if self.peek('DEF'):self.pop();name=self.pop('name')
        kind=self.pop('name')
        if kind not in self.schema:self.fail('暂不支持的节点：'+kind)
        self.expect('{');fields={};children=[]
        while not self.peek('}'):
            if not self.peek():self.fail('节点没有结束。')
            word=self.tokens[self.at][1]
            if self.fmt!='VRML2' and kind in ('Separator','Group','TransformSeparator'):
                if word not in self.schema[kind]:children.append(self.node());continue
            if word not in self.schema[kind]:self.fail('节点'+kind+'包含未知字段：'+word)
            self.pop()
            if word in fields:self.fail('字段重复：'+word)
            fields[word]=self.field(self.schema[kind][word])
        self.pop();node=dict(type=kind,name=name,fields=fields,children=children)
        if name:self.definitions[name]=node
        return node

    def read(self):
        nodes=[]
        while self.peek():nodes.append(self.node())
        return dict(format=self.fmt,nodes=nodes)


def parse_geometry_text(text,*,cancel=None):
    """Parse complete supported static ASCII syntax, retaining USE identity."""
    _check(cancel)
    if not isinstance(text,str):raise ValueError('外部几何需要文本。')
    text=text.lstrip('\ufeff');header=text.splitlines()[0].strip() if text else ''
    if re.fullmatch(r'#VRML\s+V2\.0\s+utf8',header):fmt='VRML2'
    elif re.fullmatch(r'#Inventor\s+V2\.[01]\s+ascii',header):fmt='Inventor'
    elif re.fullmatch(r'#VRML\s+V1\.0\s+ascii',header):fmt='VRML1'
    else:raise ValueError('仅支持ASCII Inventor2.0/2.1、VRML1/2静态几何；二进制或其它头部暂未支持。')
    return _Parser(text,fmt,cancel).read()
