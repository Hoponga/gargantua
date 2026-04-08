// Gargantua – real-time Schwarzschild black hole renderer
// Backward ray tracing via the Binet geodesic equation in a WebGL2 fragment shader.
//
// Units: Schwarzschild radius rs = 1 throughout.
// Disk is the equatorial plane (y = 0), orbital plane is tilted per-ray.

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;

uniform vec2  uRes;
uniform vec3  uCamPos;
uniform mat3  uCamRot;   // columns: right, up, -forward (column-major)
uniform float uFov;      // tan(half_fov)

out vec4 fragColor;

// Disk geometry
const float DISK_IN  = 3.0;    // ISCO = 3 rs (innermost stable circular orbit)
const float DISK_OUT = 12.0;

// Integration parameters
const int   STEPS = 500;
const float H     = 0.02;     // step size in orbital angle φ (radians)

// ---------------------------------------------------------------------------
// Geodesic: Binet equation for null geodesics in Schwarzschild spacetime
//   d²u/dφ² = -u + (3/2) u²,   u = 1/r
// state = (u, du/dφ)
// ---------------------------------------------------------------------------
vec2 binet(vec2 s) {
    return vec2(s.y, s.x * (1.5*s.x - 1.0));
}
vec2 rk4(vec2 s) {
    vec2 k1 = binet(s),
         k2 = binet(s + 0.5*H*k1),
         k3 = binet(s + 0.5*H*k2),
         k4 = binet(s + H*k3);
    return s + (H/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4);
}

// ---------------------------------------------------------------------------
// Procedural star field (equirectangular hash)
// ---------------------------------------------------------------------------
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5); }

vec3 sky(vec3 dir) {
    dir = normalize(dir);
    vec2 uv = vec2(atan(dir.z, dir.x), asin(clamp(dir.y, -1.0, 1.0))) * 160.0;
    vec3 col = vec3(0.003, 0.004, 0.012);  // faint nebula glow
    for (int i = 0; i < 2; i++) {
        vec2 sc   = uv * (1.0 + float(i)*1.5);
        vec2 cell = floor(sc);
        float br  = hash(cell + 13.7);
        float d   = length(fract(sc) - vec2(hash(cell), hash(cell + 7.3)));
        col += max(0.0, 1.0 - d/0.08) * br*br
             * mix(vec3(1.0, 0.85, 0.65), vec3(0.7, 0.85, 1.0), hash(cell + 21.0));
    }
    return col;
}

// ---------------------------------------------------------------------------
// Accretion disk color
//   Temperature profile: Novikov-Thorne, T(r) ~ (1 - sqrt(r_in/r)) * r^(-3/4)
//   Relativistic effects: Doppler shift + gravitational redshift
//   Beaming: I_obs = I_emit * (f_obs/f_emit)^4
// ---------------------------------------------------------------------------
vec4 diskColor(vec3 p) {
    float r = length(p);
    if (r < DISK_IN || r > DISK_OUT) return vec4(0.0);

    // Novikov-Thorne temperature (normalized)
    float T = max(0.0, 1.0 - sqrt(DISK_IN/r)) * pow(r/DISK_IN, -0.75);

    // Keplerian orbital speed: v = sqrt(M/r), M = rs/2 = 0.5
    float v   = sqrt(0.5 / r);
    vec3  vd  = normalize(cross(vec3(0.0, 1.0, 0.0), normalize(p)));

    // Doppler + gravitational redshift
    float beta = dot(vd, normalize(uCamPos - p)) * v;
    float grav = sqrt(max(0.0, 1.0 - 1.0/r));
    float freq = sqrt((1.0 + beta) / max(1e-6, 1.0 - beta)) * grav;

    float intensity = T * pow(max(0.0, freq), 4.0);  // beaming

    // Temperature → approximate blackbody color
    float t = clamp(T, 0.0, 1.0);
    vec3 col;
    if      (t < 0.33) col = mix(vec3(0.10, 0.00, 0.00), vec3(1.00, 0.25, 0.02), t/0.33);
    else if (t < 0.66) col = mix(vec3(1.00, 0.25, 0.02), vec3(1.00, 0.90, 0.50), (t-0.33)/0.33);
    else               col = mix(vec3(1.00, 0.90, 0.50), vec3(0.85, 0.90, 1.00), (t-0.66)/0.34);

    // Frequency shift: blueward/redward tint
    if (freq > 1.0) col = mix(col, vec3(0.70, 0.85, 1.00), clamp(freq - 1.0, 0.0, 1.0));
    else            col = mix(col, vec3(0.90, 0.10, 0.00), clamp(1.0 - freq, 0.0, 1.0));

    return vec4(col * intensity * 1.5, 1.0);
}

// ---------------------------------------------------------------------------
// Main: backward ray trace through Schwarzschild spacetime
// ---------------------------------------------------------------------------
void main() {
    // Pixel → camera ray
    vec2 ndc = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
    ndc.x *= uRes.x / uRes.y;
    vec3 D = normalize(uCamRot * vec3(ndc * uFov, -1.0));
    vec3 P = uCamPos;

    float r0 = length(P);
    vec3  Lv = cross(P, D);    // angular momentum direction
    float b  = length(Lv);     // impact parameter

    // Radial ray aimed at BH center: handle separately
    if (b < 1e-3) {
        fragColor = vec4(dot(D, normalize(P)) < 0.0 ? vec3(0.0) : sky(D), 1.0);
        return;
    }

    // Orbital plane basis (every geodesic lies in the plane through origin spanned by P and D)
    vec3 er   = normalize(P);          // radial direction (toward camera at φ=0)
    vec3 Norb = normalize(Lv);         // orbital plane normal
    vec3 ep   = cross(Norb, er);       // tangential direction (φ increasing)

    // Binet initial conditions:
    //   u₀ = 1/r₀
    //   u₀' = du/dφ|₀ = -(D·ê_r)/b   (from dr/dφ = D_r·r²/b, du/dφ = -D_r/b)
    vec2 state = vec2(1.0/r0, -dot(D, er)/b);

    float phi  = 0.0;
    float rEsc = max(50.0, r0 * 2.0);   // escape threshold (beyond camera distance)
    vec3  prev = P;

    for (int i = 0; i < STEPS; i++) {
        state = rk4(state);
        phi  += H;

        float u = state.x;

        // Photon crossed event horizon (r < rs = 1)
        if (u >= 1.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }

        vec3 pos = (1.0/u) * (cos(phi)*er + sin(phi)*ep);

        // Equatorial plane (y = 0) crossing → check accretion disk
        if (prev.y * pos.y < 0.0) {
            float t  = prev.y / (prev.y - pos.y);
            vec4  dc = diskColor(mix(prev, pos, t));
            if (dc.a > 0.0) { fragColor = vec4(dc.rgb, 1.0); return; }
        }

        // Photon escaped to background
        if (u < 1.0/rEsc) {
            fragColor = vec4(sky(normalize(pos - prev)), 1.0); return;
        }

        prev = pos;
    }

    // Step budget exhausted (e.g. photon near photon sphere): fall back to sky
    fragColor = vec4(sky(normalize(prev)), 1.0);
}`;

// ---------------------------------------------------------------------------
// WebGL2 setup
// ---------------------------------------------------------------------------
const canvas = document.getElementById('c');
const gl = canvas.getContext('webgl2');
if (!gl) { document.body.innerHTML = '<p style="color:red;padding:20px">WebGL2 not supported</p>'; }

function compileShader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
        throw new Error(gl.getShaderInfoLog(s));
    return s;
}

const prog = gl.createProgram();
gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VERT));
gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FRAG));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);

// Full-screen quad
const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
const buf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const aPos = gl.getAttribLocation(prog, 'aPos');
gl.enableVertexAttribArray(aPos);
gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

const uRes    = gl.getUniformLocation(prog, 'uRes');
const uCamPos = gl.getUniformLocation(prog, 'uCamPos');
const uCamRot = gl.getUniformLocation(prog, 'uCamRot');
const uFov    = gl.getUniformLocation(prog, 'uFov');

gl.uniform1f(uFov, Math.tan(30 * Math.PI / 180));  // 60° vertical FoV

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------
const cross3 = (a, b) => [
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0]
];
const norm3 = v => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0]/l, v[1]/l, v[2]/l];
};

// Camera look-at matrix (column-major mat3: [right | up | -forward])
// In shader: mat * (ndc*fov, -1) = ndc.x*right + ndc.y*up + forward
function camMatrix(eye) {
    const fwd = norm3([-eye[0], -eye[1], -eye[2]]);
    const wu  = Math.abs(fwd[1]) > 0.99 ? [1,0,0] : [0,1,0];
    const r   = norm3(cross3(fwd, wu));
    const u   = cross3(r, fwd);
    return new Float32Array([r[0],r[1],r[2], u[0],u[1],u[2], -fwd[0],-fwd[1],-fwd[2]]);
}

// ---------------------------------------------------------------------------
// Camera state (spherical coordinates, camera orbits the black hole)
// ---------------------------------------------------------------------------
let camTheta  = 1.30;   // polar angle from +y: 1.30 rad ≈ 74° → ~16° above disk
let camPhi    = 0.30;   // azimuthal angle
let camRadius = 20.0;   // distance from BH in rs units

// Mouse orbit + scroll zoom
let dragging = false, lastX = 0, lastY = 0;
canvas.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup',   () => { dragging = false; });
window.addEventListener('mousemove', e => {
    if (!dragging) return;
    camPhi   += (e.clientX - lastX) * 0.005;
    camTheta += (e.clientY - lastY) * 0.005;
    camTheta  = Math.max(0.05, Math.min(Math.PI - 0.05, camTheta));
    lastX = e.clientX; lastY = e.clientY;
});
canvas.addEventListener('wheel', e => {
    camRadius *= 1.0 + e.deltaY * 0.001;
    camRadius  = Math.max(2.5, Math.min(100.0, camRadius));
    e.preventDefault();
}, { passive: false });

// Touch orbit support
let lastTouchX = 0, lastTouchY = 0, lastTouchDist = 0;
canvas.addEventListener('touchstart', e => {
    e.preventDefault();
    if (e.touches.length === 1) {
        lastTouchX = e.touches[0].clientX; lastTouchY = e.touches[0].clientY;
    } else if (e.touches.length === 2) {
        lastTouchDist = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY);
    }
}, { passive: false });
canvas.addEventListener('touchmove', e => {
    e.preventDefault();
    if (e.touches.length === 1) {
        camPhi   += (e.touches[0].clientX - lastTouchX) * 0.005;
        camTheta += (e.touches[0].clientY - lastTouchY) * 0.005;
        camTheta  = Math.max(0.05, Math.min(Math.PI - 0.05, camTheta));
        lastTouchX = e.touches[0].clientX; lastTouchY = e.touches[0].clientY;
    } else if (e.touches.length === 2) {
        const dist = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY);
        camRadius *= lastTouchDist / dist;
        camRadius  = Math.max(2.5, Math.min(100.0, camRadius));
        lastTouchDist = dist;
    }
}, { passive: false });

// ---------------------------------------------------------------------------
// Render loop
// ---------------------------------------------------------------------------
function resize() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resize);
resize();

function render() {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(uRes, canvas.width, canvas.height);

    const eye = [
        camRadius * Math.sin(camTheta) * Math.cos(camPhi),
        camRadius * Math.cos(camTheta),
        camRadius * Math.sin(camTheta) * Math.sin(camPhi),
    ];
    gl.uniform3fv(uCamPos, eye);
    gl.uniformMatrix3fv(uCamRot, false, camMatrix(eye));

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    requestAnimationFrame(render);
}
requestAnimationFrame(render);
