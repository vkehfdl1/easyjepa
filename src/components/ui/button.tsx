import * as React from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-lg text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-zinc-300/60 disabled:pointer-events-none disabled:opacity-45 cursor-pointer select-none [&_svg]:pointer-events-none [&_svg]:shrink-0',
  {
    variants: {
      variant: {
        default: 'bg-zinc-50 text-zinc-950 hover:bg-zinc-200 active:bg-zinc-300',
        secondary:
          'border border-white/10 bg-zinc-900/90 text-zinc-100 hover:bg-zinc-800 hover:border-white/15',
        outline:
          'border border-white/10 bg-zinc-950/70 text-zinc-200 hover:bg-zinc-900 hover:text-zinc-50',
        ghost: 'text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100',
        destructive:
          'border border-red-500/25 bg-red-500/15 text-red-300 hover:bg-red-500/25 hover:text-red-200',
        link: 'text-zinc-200 underline-offset-4 hover:underline',
      },
      size: {
        default: 'h-9 px-3.5 text-sm',
        sm: 'h-8 px-3 text-xs',
        xs: 'h-7 px-2.5 text-xs',
        lg: 'h-10 px-5 text-sm',
        icon: 'h-8 w-8 p-0',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, children, ...props }, ref) => {
    const classes = cn(buttonVariants({ variant, size, className }));

    if (asChild && React.isValidElement<{ className?: string }>(children)) {
      return React.cloneElement(children, {
        ...props,
        className: cn(classes, children.props.className),
      });
    }

    return (
      <button ref={ref} className={classes} {...props}>
        {children}
      </button>
    );
  },
);
Button.displayName = 'Button';

export { Button, buttonVariants };
