//! Minimal zero-dependency strict RFC 8259 JSON parser for `fitq_manifest.json` and `safetensors` headers.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonVal, String> {
    let bytes = src.as_bytes();
    let mut pos = skip_ws(bytes, 0);
    let val = parse_value(bytes, &mut pos, 0)?;
    pos = skip_ws(bytes, pos);
    if pos != bytes.len() {
        return Err(format!("trailing JSON bytes at offset {pos}"));
    }
    Ok(val)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn parse_value(b: &[u8], i: &mut usize, depth: usize) -> Result<JsonVal, String> {
    if depth > 64 {
        return Err("JSON nesting depth > 64".into());
    }
    *i = skip_ws(b, *i);
    if *i >= b.len() {
        return Err("unexpected EOF in JSON".into());
    }
    match b[*i] {
        b'{' => parse_object(b, i, depth + 1),
        b'[' => parse_array(b, i, depth + 1),
        b'"' => Ok(JsonVal::Str(parse_string(b, i)?)),
        b't' => {
            if b.get(*i..*i + 4) == Some(b"true") {
                *i += 4;
                Ok(JsonVal::Bool(true))
            } else {
                Err(format!("invalid token at {}", *i))
            }
        }
        b'f' => {
            if b.get(*i..*i + 5) == Some(b"false") {
                *i += 5;
                Ok(JsonVal::Bool(false))
            } else {
                Err(format!("invalid token at {}", *i))
            }
        }
        b'n' => {
            if b.get(*i..*i + 4) == Some(b"null") {
                *i += 4;
                Ok(JsonVal::Null)
            } else {
                Err(format!("invalid token at {}", *i))
            }
        }
        b'-' | b'0'..=b'9' => parse_number(b, i),
        ch => Err(format!("unexpected JSON char '{}' at {}", ch as char, *i)),
    }
}

fn parse_object(b: &[u8], i: &mut usize, depth: usize) -> Result<JsonVal, String> {
    *i += 1;
    *i = skip_ws(b, *i);
    let mut map = BTreeMap::new();
    if *i < b.len() && b[*i] == b'}' {
        *i += 1;
        return Ok(JsonVal::Obj(map));
    }
    loop {
        *i = skip_ws(b, *i);
        if *i >= b.len() || b[*i] != b'"' {
            return Err(format!("expected string key at {}", *i));
        }
        let key = parse_string(b, i)?;
        *i = skip_ws(b, *i);
        if *i >= b.len() || b[*i] != b':' {
            return Err(format!("expected ':' at {}", *i));
        }
        *i += 1;
        let val = parse_value(b, i, depth)?;
        if map.insert(key.clone(), val).is_some() {
            return Err(format!("duplicate JSON key '{key}'"));
        }
        *i = skip_ws(b, *i);
        if *i >= b.len() {
            return Err("unterminated JSON object".into());
        }
        match b[*i] {
            b'}' => {
                *i += 1;
                return Ok(JsonVal::Obj(map));
            }
            b',' => *i += 1,
            _ => return Err(format!("expected ',' or '}}' at {}", *i)),
        }
    }
}

fn parse_array(b: &[u8], i: &mut usize, depth: usize) -> Result<JsonVal, String> {
    *i += 1;
    *i = skip_ws(b, *i);
    let mut vec = Vec::new();
    if *i < b.len() && b[*i] == b']' {
        *i += 1;
        return Ok(JsonVal::Arr(vec));
    }
    loop {
        vec.push(parse_value(b, i, depth)?);
        *i = skip_ws(b, *i);
        if *i >= b.len() {
            return Err("unterminated JSON array".into());
        }
        match b[*i] {
            b']' => {
                *i += 1;
                return Ok(JsonVal::Arr(vec));
            }
            b',' => *i += 1,
            _ => return Err(format!("expected ',' or ']' at {}", *i)),
        }
    }
}

fn parse_string(b: &[u8], i: &mut usize) -> Result<String, String> {
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let ch = b[*i];
        *i += 1;
        if ch == b'"' {
            return Ok(out);
        }
        if ch == b'\\' {
            if *i >= b.len() {
                return Err("unterminated string escape".into());
            }
            let esc = b[*i];
            *i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let cp = parse_hex4(b, i)?;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if b.get(*i..*i + 2) != Some(b"\\u") {
                            return Err("missing UTF-16 low surrogate".into());
                        }
                        *i += 2;
                        let lo = parse_hex4(b, i)?;
                        if !(0xDC00..=0xDFFF).contains(&lo) {
                            return Err("invalid UTF-16 low surrogate".into());
                        }
                        let full =
                            0x10000 + (((cp - 0xD800) as u32) << 10) + ((lo - 0xDC00) as u32);
                        let c = char::from_u32(full).ok_or("invalid surrogate scalar")?;
                        out.push(c);
                    } else {
                        let c = char::from_u32(cp as u32).ok_or("invalid unicode escape")?;
                        out.push(c);
                    }
                }
                _ => return Err(format!("invalid escape '\\{}'", esc as char)),
            }
        } else if ch < 0x20 {
            return Err("unescaped control character in JSON string".into());
        } else {
            let start = *i - 1;
            while *i < b.len() && b[*i] != b'"' && b[*i] != b'\\' && b[*i] >= 0x20 {
                *i += 1;
            }
            let s = core::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
            out.push_str(s);
        }
    }
    Err("unterminated JSON string".into())
}

fn parse_hex4(b: &[u8], i: &mut usize) -> Result<u16, String> {
    if *i + 4 > b.len() {
        return Err("truncated \\uXXXX escape".into());
    }
    let s = core::str::from_utf8(&b[*i..*i + 4]).map_err(|e| e.to_string())?;
    *i += 4;
    u16::from_str_radix(s, 16).map_err(|e| e.to_string())
}

fn parse_number(b: &[u8], i: &mut usize) -> Result<JsonVal, String> {
    let start = *i;
    if b[*i] == b'-' {
        *i += 1;
    }
    let mut is_float = false;
    while *i < b.len() && b[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i < b.len() && b[*i] == b'.' {
        is_float = true;
        *i += 1;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
    }
    if *i < b.len() && matches!(b[*i], b'e' | b'E') {
        is_float = true;
        *i += 1;
        if *i < b.len() && matches!(b[*i], b'+' | b'-') {
            *i += 1;
        }
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
    }
    let s = core::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
    if !is_float {
        if let Ok(v) = s.parse::<i64>() {
            return Ok(JsonVal::Int(v));
        }
    }
    let f = s.parse::<f64>().map_err(|e| e.to_string())?;
    if !f.is_finite() {
        return Err(format!("non-finite JSON number '{s}' refused"));
    }
    Ok(JsonVal::Float(f))
}
