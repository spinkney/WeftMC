// Standard normal whose log density outside |x| < 4 is set by `mode`:
// 0 leaves it alone, 1 makes it -inf (zero density), 2 makes it +inf, 3 raises an error.
data {
  int<lower=0, upper=3> mode;
}
parameters {
  real x;
}
model {
  x ~ std_normal();
  if (abs(x) > 4) {
    if (mode == 1) {
      target += negative_infinity();
    }
    if (mode == 2) {
      target += positive_infinity();
    }
    if (mode == 3) {
      reject("outside the support");
    }
  }
}
