// Separate bounded functional probe; native checker scores and raw outputs are unchanged.
#![forbid(unsafe_code)]

fn factorial(n: u64) -> u64 {
    if n == 0 {
        return 1
    } else {
        let mut result = 1;
        for i in 1..n {
            result *= i;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::factorial;
    #[test]
    fn factorial_0() { assert_eq!(factorial(0), 1); }
    #[test]
    fn factorial_1() { assert_eq!(factorial(1), 1); }
    #[test]
    fn factorial_2() { assert_eq!(factorial(2), 2); }
    #[test]
    fn factorial_5() { assert_eq!(factorial(5), 120); }
    #[test]
    fn factorial_10() { assert_eq!(factorial(10), 3628800); }
    #[test]
    fn factorial_20() { assert_eq!(factorial(20), 2432902008176640000); }
}
