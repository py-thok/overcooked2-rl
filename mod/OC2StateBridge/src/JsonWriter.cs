using System.Text;

namespace OC2StateBridge
{
    /// <summary>Minimal JSON writer (net35 has no built-in JSON).</summary>
    public class JsonWriter
    {
        private readonly StringBuilder _sb;
        private bool _needsComma;

        public JsonWriter(StringBuilder sb) { _sb = sb; }

        private void Comma()
        {
            if (_needsComma) _sb.Append(',');
            _needsComma = true;
        }

        public void BeginObject() { Comma(); _sb.Append('{'); _needsComma = false; }
        public void EndObject() { _sb.Append('}'); _needsComma = true; }
        public void BeginArray() { Comma(); _sb.Append('['); _needsComma = false; }
        public void EndArray() { _sb.Append(']'); _needsComma = true; }

        public void Key(string k)
        {
            Comma();
            _sb.Append('"').Append(k).Append("\":");
            _needsComma = false;
        }

        public void Value(string s)
        {
            Comma();
            if (s == null) { _sb.Append("null"); return; }
            _sb.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': _sb.Append("\\\""); break;
                    case '\\': _sb.Append("\\\\"); break;
                    case '\n': _sb.Append("\\n"); break;
                    case '\r': _sb.Append("\\r"); break;
                    case '\t': _sb.Append("\\t"); break;
                    default:
                        if (c < ' ') _sb.Append("\\u").Append(((int)c).ToString("x4"));
                        else _sb.Append(c);
                        break;
                }
            }
            _sb.Append('"');
        }

        private static readonly char[] _digitBuf = new char[24];

        private void AppendLong(long v)
        {
            if (v == 0) { _sb.Append('0'); return; }
            if (v == long.MinValue) { _sb.Append("-9223372036854775808"); return; }
            if (v < 0) { _sb.Append('-'); v = -v; }
            int n = 0;
            while (v > 0)
            {
                long q = v / 10;
                _digitBuf[n++] = (char)('0' + (int)(v - q * 10));
                v = q;
            }
            for (int i = n - 1; i >= 0; i--) _sb.Append(_digitBuf[i]);
        }

        private void AppendInt(int v)
        {
            if (v >= 0 && v < 10) { _sb.Append((char)('0' + v)); return; }
            AppendLong(v);
        }

        public void Value(int v) { Comma(); AppendInt(v); }
        public void Value(long v) { Comma(); AppendLong(v); }
        public void Value(bool v) { Comma(); _sb.Append(v ? "true" : "false"); }
        public void Value(float v)
        {
            Comma();
            // Guard against NaN/Infinity which are invalid JSON
            if (float.IsNaN(v) || float.IsInfinity(v)) { _sb.Append("null"); return; }
            if (v == 0f) { _sb.Append('0'); return; }
            double d = v;
            double abs = d < 0.0 ? -d : d;
            // Fast zero-alloc fixed-point formatter (4 decimals = 0.1mm precision; exact integer fast path).
            // Eliminates hundreds of string allocations/step leaked permanently under GC_DONT_GC=1!
            if (abs < 1000000.0 && abs >= 0.00005)
            {
                long scaled = (long)System.Math.Floor(abs * 10000.0 + 0.5);
                if (scaled == 0) { _sb.Append('0'); return; }
                if (d < 0.0) _sb.Append('-');
                long intPart = scaled / 10000;
                long frac = scaled - intPart * 10000;
                AppendLong(intPart);
                if (frac != 0)
                {
                    _sb.Append('.');
                    long d1 = frac / 1000; frac -= d1 * 1000;
                    long d2 = frac / 100; frac -= d2 * 100;
                    long d3 = frac / 10; long d4 = frac - d3 * 10;
                    _sb.Append((char)('0' + (int)d1));
                    if (d2 != 0 || d3 != 0 || d4 != 0)
                    {
                        _sb.Append((char)('0' + (int)d2));
                        if (d3 != 0 || d4 != 0)
                        {
                            _sb.Append((char)('0' + (int)d3));
                            if (d4 != 0) _sb.Append((char)('0' + (int)d4));
                        }
                    }
                }
                return;
            }
            _sb.Append(v.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        }
        public void Null() { Comma(); _sb.Append("null"); }
    }
}
